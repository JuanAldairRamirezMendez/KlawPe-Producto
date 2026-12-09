"""Implementación oficial de inferencia AIRE (ensamble U-Net multi-rama).

Integra exactamente la arquitectura ``UNetDS``, el preprocesamiento temporal/espacial
y el ensamble ``Downscaler`` entregados en ``aire_infer.py`` para ``modelo_aire.pt``,
añadiendo auditoría estática de opcodes pickle y carga segura por lista blanca antes
de deserializar objetos NumPy del checkpoint.
"""
from __future__ import annotations

import collections
import hashlib
from pathlib import Path
import pickletools
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

VARS = ["RH", "T", "U", "V"]
UNITS = ["%", "K", "m/s", "m/s"]
NY, NX = 70, 35
TNAMES = ["dem", "dzdx_s4", "dzdy_s4", "dzdx_s8", "dzdy_s8", "pend_s8", "curv_s4", "curv_s8"]

_ALLOWED_PICKLE_GLOBALS = frozenset(
    {
        "_codecs encode",
        "collections OrderedDict",
        "numpy dtype",
        "numpy ndarray",
        "numpy._core.multiarray _reconstruct",
        "numpy.core.multiarray _reconstruct",
        "torch FloatStorage",
        "torch HalfStorage",
        "torch BFloat16Storage",
        "torch IntStorage",
        "torch LongStorage",
        "torch._utils _rebuild_tensor_v2",
        "torch.torch_version TorchVersion",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_aire_checkpoint_pickle(path: str | Path) -> list[str]:
    """Desensambla opcodes pickle de un archivo ``.pt`` sin ejecutar código y valida lista blanca."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"No existe checkpoint AIRE en '{ckpt_path}'")

    globals_found: set[str] = set()
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        pkl_names = [name for name in zf.namelist() if name.endswith("data.pkl")]
        if not pkl_names:
            raise ValueError(f"Checkpoint '{ckpt_path}' no contiene data.pkl estándar de PyTorch")
        for pkl_name in pkl_names:
            with zf.open(pkl_name, "r") as fh:
                for op, arg, _pos in pickletools.genops(fh):
                    if op.name in {"GLOBAL", "STACK_GLOBAL"}:
                        globals_found.add(str(arg))

    unexpected = sorted(globals_found - _ALLOWED_PICKLE_GLOBALS)
    if unexpected:
        raise ValueError(
            "Checkpoint rechazado por auditoría de seguridad pickle; "
            f"globales no permitidos: {unexpected}"
        )
    return sorted(globals_found)


def _aire_safe_globals_list() -> list[Any]:
    allowed: list[Any] = [
        np.ndarray,
        np.dtype,
        collections.OrderedDict,
        torch.torch_version.TorchVersion,
    ]
    import codecs

    allowed.append(codecs.encode)
    multiarray = getattr(getattr(np, "_core", None), "multiarray", None) or getattr(
        getattr(np, "core", None), "multiarray", None
    )
    if multiarray is not None and hasattr(multiarray, "_reconstruct"):
        allowed.append(multiarray._reconstruct)

    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for name in (
            "Float32DType",
            "Float64DType",
            "Int64DType",
            "Int32DType",
            "BoolDType",
            "UInt8DType",
        ):
            dtype_cls = getattr(dtypes_mod, name, None)
            if dtype_cls is not None:
                allowed.append(dtype_cls)
    return allowed


def safe_load_aire_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[dict[str, Any], str]:
    """Verifica SHA-256 + opcodes pickle y carga el checkpoint AIRE usando safe_globals/weights_only=True."""
    ckpt_path = Path(path)
    sha256 = _sha256_file(ckpt_path)
    audit_aire_checkpoint_pickle(ckpt_path)

    safe_globals_fn = getattr(torch.serialization, "safe_globals", None)
    if safe_globals_fn is not None:
        with safe_globals_fn(_aire_safe_globals_list()):
            bundle = torch.load(ckpt_path, map_location=device, weights_only=True)
    else:  # pragma: no cover - respaldo solo para versiones antiguas sin safe_globals tras auditoría estática
        bundle = torch.load(ckpt_path, map_location=device, weights_only=False)

    if not isinstance(bundle, dict):
        raise ValueError("El checkpoint AIRE debe serializar un diccionario raíz")
    required_top = ("meta", "static", "norm", "models")
    missing_top = [k for k in required_top if k not in bundle]
    if missing_top:
        raise ValueError(f"Faltan secciones requeridas en checkpoint AIRE: {missing_top}")
    return bundle, sha256


# Tiempo
def _dt(times: Any) -> pd.DatetimeIndex:
    dt = pd.DatetimeIndex(pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H"))
    if not dt.is_monotonic_increasing or dt.duplicated().any():
        raise ValueError("times debe estar ordenado y sin duplicados")
    return dt


def idx_lag(dt: pd.DatetimeIndex, lag_h: int) -> np.ndarray:
    """Índice de t-lag. Si esa hora no existe usa la siguiente disponible, nunca una más antigua."""
    return np.searchsorted(dt.values, (dt - pd.Timedelta(hours=lag_h)).values, side="left")


def idx_00(dt: pd.DatetimeIndex) -> np.ndarray:
    """Primera hora disponible del mismo día UTC (normalmente las 00, cuando se reinicia WRF)."""
    return np.searchsorted(dt.values, dt.normalize().values, side="left")


def cummean_dia(Xc: np.ndarray, dt: pd.DatetimeIndex) -> np.ndarray:
    out = np.empty_like(Xc)
    day = dt.normalize()
    for dd in np.unique(day):
        ix = np.where(day == dd)[0]
        out[ix] = np.cumsum(Xc[ix], axis=0) / np.arange(1, len(ix) + 1)[:, None, None, None]
    return out


# Estáticos
def bilinear_matrix(
    glat: np.ndarray,
    glon: np.ndarray,
    wlat: np.ndarray,
    wlon: np.ndarray,
) -> np.ndarray:
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    lat, lon = LAT.ravel(), LON.ravel()
    i = np.clip(np.searchsorted(glat, lat) - 1, 0, len(glat) - 2)
    j = np.clip(np.searchsorted(glon, lon) - 1, 0, len(glon) - 2)
    fy = (lat - glat[i]) / (glat[i + 1] - glat[i])
    fx = (lon - glon[j]) / (glon[j + 1] - glon[j])
    W = np.zeros((lat.size, len(glat) * len(glon)), np.float32)
    r, n = np.arange(lat.size), len(glon)
    for di, dj, w in [
        (0, 0, (1 - fy) * (1 - fx)),
        (1, 0, fy * (1 - fx)),
        (0, 1, (1 - fy) * fx),
        (1, 1, fy * fx),
    ]:
        np.add.at(W, (r, (i + di) * n + (j + dj)), w)
    return W


# Features
def to_fine(Xc: np.ndarray, W: np.ndarray) -> np.ndarray:
    n, c = Xc.shape[0], Xc.shape[-1]
    return np.matmul(W, Xc.reshape(n, -1, c)).reshape(n, NY, NX, c)


def build_inputs(
    X_north: np.ndarray,
    times: Any,
    static: dict[str, Any],
    need_seq: bool = False,
) -> dict[str, np.ndarray]:
    """Arma las entradas del modelo para todas las horas de X (fila 0 al norte)."""
    X = np.ascontiguousarray(np.asarray(X_north, np.float32)[:, ::-1])  # fila 0 = sur
    if X.shape[1:] != (17, 13, 4):
        raise ValueError(f"X debe ser (n,17,13,4); llegó {X.shape}")
    dt = _dt(times)
    W = static["W"]
    i1, i2, i00 = idx_lag(dt, 1), idx_lag(dt, 2), idx_00(dt)
    cm = cummean_dia(X, dt)
    g, g1, g2, g00, gcm = (to_fine(a, W) for a in (X, X[i1], X[i2], X[i00], cm))
    lad = (g[..., 2] * static["dzdx_s8"] + g[..., 3] * static["dzdy_s8"]) * 1e3
    fine = np.concatenate([g, g1, g2, g - g00, gcm], -1).transpose(0, 3, 1, 2)  # (n,20,70,35)
    fine = np.concatenate([fine, lad[:, None]], 1).astype(np.float32)  # (n,21,70,35)
    coar = np.concatenate([X, X[i1], X[i2], X - X[i00], cm], -1).transpose(0, 3, 1, 2).astype(np.float32)
    z = static["zona"]
    scal = np.concatenate([X[:, z].mean(1), X[:, z].std(1), X.mean((1, 2))], 1).astype(np.float32)
    out: dict[str, np.ndarray] = {
        "fine": fine,
        "coar": coar,
        "scal": scal,
        "hour": dt.hour.values.astype(np.int64),
        "xint": g.astype(np.float32),
    }
    if need_seq:
        out["seq"] = (
            np.stack([X[idx_lag(dt, lag)] for lag in (5, 4, 3, 2, 1, 0)], 1)
            .transpose(0, 1, 4, 2, 3)
            .astype(np.float32)
        )
    return out


# Arquitectura
class FiLM(nn.Module):
    def __init__(self, cond: int, ch: int) -> None:
        super().__init__()
        self.l = nn.Linear(cond, 2 * ch)
        nn.init.zeros_(self.l.weight)
        nn.init.zeros_(self.l.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g, b = self.l(c).chunk(2, 1)
        return x * (1 + g[..., None, None]) + b[..., None, None]


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, cond: int, drop: float = 0.0) -> None:
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout)
        self.c2, self.n2 = nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout)
        self.film, self.drop = FiLM(cond, cout), nn.Dropout2d(drop)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.n1(self.c1(x)))
        h = self.drop(self.film(h, c))
        return F.gelu(self.n2(self.c2(h)) + self.skip(x))


class ConvLSTMEnc(nn.Module):
    def __init__(self, cin: int, ch: int = 32) -> None:
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, 3, padding=1)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        B, T, _, H, W = seq.shape
        h = seq.new_zeros(B, self.ch, H, W)
        c = torch.zeros_like(h)
        for t in range(T):
            i, f, o, g = self.conv(torch.cat([seq[:, t], h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
        return h


class AttnBlock(nn.Module):
    def __init__(self, ch: int, n_tok: int = 180, heads: int = 4) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_tok, ch))
        self.n1, self.n2 = nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.att = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(ch, 2 * ch), nn.GELU(), nn.Linear(2 * ch, ch))
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos
        a = self.n1(t)
        t = t + self.att(a, a, a, need_weights=False)[0]
        t = t + self.mlp(self.n2(t))
        return x + self.gate * t.transpose(1, 2).reshape(B, C, H, W)


class UNetDS(nn.Module):
    """U-Net que predice la corrección sobre GFS + sesgo con rama de baja resolución y FiLM horario."""

    def __init__(
        self,
        grid: np.ndarray | torch.Tensor,
        c_fine: int = 41,
        c_coarse: int = 20,
        n_scal: int = 12,
        widths: tuple[int, int, int] = (32, 64, 96),
        cond: int = 64,
        wc: int = 64,
        drop: float = 0.1,
        lstm: bool = False,
        attn: bool = False,
        dec_mult: float = 1.0,
    ) -> None:
        super().__init__()
        w0, w1, w2 = widths
        u1, u0 = int(round(w1 * dec_mult / 8) * 8), int(round(w0 * dec_mult / 8) * 8)
        self.register_buffer("grid", torch.as_tensor(grid, dtype=torch.float32)[None], persistent=False)
        self.hemb = nn.Embedding(24, 16)
        self.cond = nn.Sequential(nn.Linear(16 + n_scal, cond), nn.GELU(), nn.Linear(cond, cond))
        self.cenc = nn.Sequential(
            nn.Conv2d(c_coarse, wc, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(wc, wc, 3, padding=1),
            nn.GELU(),
        )
        self.lstm = ConvLSTMEnc(4, 32) if lstm else None
        self.static = nn.Parameter(torch.zeros(1, 8, NY, NX))
        cin = c_fine + wc + (32 if lstm else 0) + 8
        self.e1, self.e2 = Block(cin, w0, cond), Block(w0, w1, cond)
        self.mid = Block(w1, w2, cond, drop=drop)
        self.attn = AttnBlock(w2) if attn else None
        self.d2, self.d1 = Block(w2 + w1, u1, cond, drop=drop), Block(u1 + w0, u0, cond, drop=drop / 2)
        self.extra = Block(u0, u0, cond) if dec_mult > 1 else None
        self.out = nn.Conv2d(u0, 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        xf: torch.Tensor,
        xc: torch.Tensor,
        h: torch.Tensor,
        s: torch.Tensor,
        xq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = xf.shape[0]
        c = self.cond(torch.cat([self.hemb(h), s], 1))
        g = self.cenc(xc)
        if self.lstm is not None:
            g = torch.cat([g, self.lstm(xq)], 1)
        fc = F.grid_sample(g, self.grid.expand(B, -1, -1, -1), align_corners=True)
        x = torch.cat([xf, fc, self.static.expand(B, -1, -1, -1)], 1)
        x = F.pad(x, (0, 40 - NX, 0, 72 - NY), mode="replicate")
        e1 = self.e1(x, c)
        e2 = self.e2(F.avg_pool2d(e1, 2), c)
        m = self.mid(F.avg_pool2d(e2, 2), c)
        if self.attn is not None:
            m = self.attn(m)
        u2 = self.d2(torch.cat([F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False), e2], 1), c)
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1), c)
        if self.extra is not None:
            u1 = self.extra(u1, c)
        return self.out(u1)[..., :NY, :NX]


def build_model(cfg: dict[str, Any], grid: np.ndarray | torch.Tensor) -> UNetDS:
    return UNetDS(
        grid,
        widths=tuple(cfg["widths"]),
        drop=cfg.get("drop", 0.1),
        lstm=cfg.get("lstm", False),
        attn=cfg.get("attn", False),
        dec_mult=cfg.get("dec_mult", 1.0),
    )


class Norm:
    """Normalización y tablas por hora y celda (sesgo, climatología y su desviación)."""

    def __init__(self, d: dict[str, Any], device: str = "cpu") -> None:
        self.d = d
        tt = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.mf, self.sf = tt(d["mf"])[:, None, None], tt(d["sf"])[:, None, None]
        self.mc, self.sc = tt(d["mc"])[:, None, None], tt(d["sc"])[:, None, None]
        self.ms, self.ss = tt(d["ms"]), tt(d["ss"])
        self.hourly = tt(d["hourly"])  # (24,12,70,35) ya normalizado
        self.bias = tt(d["bias"]).permute(0, 3, 1, 2)  # (24,4,70,35)
        self.rsd = tt(d["rsd"])[:, None, None]
        self.terr = tt(d["terr"])
        self.device = device

    def batch(
        self, inp: dict[str, np.ndarray], ix: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        dev = self.device
        tt = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        h = torch.as_tensor(inp["hour"][ix], device=dev, dtype=torch.long)
        xf = (tt(inp["fine"][ix]) - self.mf) / self.sf
        xf = torch.cat([xf, self.terr.expand(len(ix), -1, -1, -1), self.hourly[h]], 1)
        xc = (tt(inp["coar"][ix]) - self.mc) / self.sc
        s = (tt(inp["scal"][ix]) - self.ms) / self.ss
        base = tt(inp["xint"][ix]).permute(0, 3, 1, 2) + self.bias[h]
        xq = None
        if "seq" in inp:
            xq = (tt(inp["seq"][ix]) - self.mc[:4][None]) / self.sc[:4][None]
        return xf, xc, h, s, base, xq


def predict_model(
    model: nn.Module,
    norm: Norm,
    inp: dict[str, np.ndarray],
    ix: np.ndarray,
    bs: int = 64,
) -> np.ndarray:
    """Predicción en unidades físicas. A las 00 UTC devuelve GFS + sesgo porque WRF recién se reinicia."""
    model.eval()
    out: list[np.ndarray] = []
    with torch.inference_mode():
        for s in range(0, len(ix), bs):
            xf, xc, h, sc, base, xq = norm.batch(inp, ix[s : s + bs])
            P = base + model(xf, xc, h, sc, xq) * norm.rsd
            P = torch.where((h == 0)[:, None, None, None], base, P)
            out.append(P.permute(0, 2, 3, 1).cpu().numpy())
    P_out = np.concatenate(out, axis=0)
    P_out[..., 0] = np.clip(P_out[..., 0], 0.0, 100.0)
    return P_out


class Downscaler:
    """Ensamble completo de Christian con carga segura strict=True."""

    def __init__(self, path: str | Path = "modelo_aire.pt", device: str = "cpu") -> None:
        bundle, sha256 = safe_load_aire_checkpoint(path, device=device)
        self.weights_sha256: str = sha256
        self.meta: dict[str, Any] = dict(bundle["meta"])
        self.static: dict[str, Any] = dict(bundle["static"])
        for req_s in ("W", "terr", "grid", "zona", "dzdx_s8", "dzdy_s8", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons", "dem"):
            if req_s not in self.static:
                raise ValueError(f"Falta clave estática requerida '{req_s}' en checkpoint AIRE")
        for req_n in ("mf", "sf", "mc", "sc", "ms", "ss", "hourly", "bias", "rsd"):
            if req_n not in bundle["norm"]:
                raise ValueError(f"Falta clave de normalización '{req_n}' en checkpoint AIRE")

        self.norm = Norm(dict(bundle["norm"], terr=self.static["terr"]), device=device)
        raw_models = bundle["models"]
        if not isinstance(raw_models, list) or not raw_models:
            raise ValueError("El checkpoint AIRE debe incluir al menos un modelo en 'models'")

        self.models: list[tuple[str, int, UNetDS]] = []
        for idx, m in enumerate(raw_models):
            if not isinstance(m, dict) or "cfg" not in m or "state_dict" not in m:
                raise ValueError(f"Entrada inválida en models[{idx}] del checkpoint AIRE")
            net = build_model(m["cfg"], self.static["grid"]).to(device)
            net.load_state_dict(m["state_dict"], strict=True)
            net.eval()
            self.models.append((str(m.get("variant", "aire")), int(m.get("seed", idx)), net))

        self.need_seq: bool = any(bool(m["cfg"].get("lstm", False)) for m in raw_models)
        self.device = device

    def __repr__(self) -> str:
        return (
            f"Downscaler({len(self.models)} modelos: {sorted(set(v for v, _, _ in self.models))} - "
            f"sesgo de {self.meta.get('ventana_sesgo')} días hasta {self.meta.get('sesgo_hasta')})"
        )

    def predict(
        self,
        X_north: np.ndarray,
        times: Any,
        horas: np.ndarray | list[int] | None = None,
        return_members: bool = False,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X_north: GFS (n,17,13,4) con RH (%), T (K), U y V (m/s), fila 0 al norte. times: 'YYYYMMDDHH' UTC."""
        inp = build_inputs(X_north, times, self.static, need_seq=self.need_seq)
        n = len(inp["hour"])
        ix = (
            np.arange(n)
            if horas is None
            else (np.where(horas)[0] if np.asarray(horas).dtype == bool else np.asarray(horas, dtype=np.int64))
        )
        preds = np.stack([predict_model(net, self.norm, inp, ix, bs=batch_size) for _, _, net in self.models])
        P, S = preds.mean(0), preds.std(0)
        P[..., 0] = np.clip(P[..., 0], 0.0, 100.0)
        return (P, S, preds) if return_members else (P, S)
