"""Validación científica reproducible: GFS (27 km), KlawPe (3 km) vs WRF (3 km oficial).

Calcula RMSE y MAE por variable, detección de condiciones de frío (< 0, < 5, < 8 °C),
tiempos de inferencia, diferencias de temperatura, mapas espaciales comparativos con idéntica
región/unidades/instante/escala y series temporales comparadas para dos obras representativas,
exportando archivos reutilizables por P1 y P2.

ADVERTENCIA CIENTÍFICA OBLIGATORIA:
- WRF es la simulación numérica de referencia del dataset oficial; NO son mediciones
  instrumentales de estación meteorológica.
- El modelo estima variables meteorológicas (RH, T, U, V); NO predice directamente
  daños ni fisuras en el concreto.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from ml.architecture.terrain_encoder import compute_terrain_features
from ml.inference.contracts import LIMA_TZ, load_static, parse_times
from ml.inference.grid_builder import kelvin_to_celsius, wind_uv_to_speed_kmh
from ml.inference.point_extractor import point_index
from ml.model.registry import ModelRegistry

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
VARS = ("RH", "T", "U", "V")
COLD_THRESHOLDS_C = (0.0, 5.0, 8.0)
DEFAULT_OBRAS = (
    ("Huaraz (Valle ~3210 m)", -9.5338, -77.5231),
    ("Llanganuco (Altura ~4504 m)", -9.0500, -77.6000),
)


def resolve_default_data_file(filename: str) -> Path:
    env_var = "KLAWPE_TRAIN_PATH" if filename == "train.npz" else "KLAWPE_STATIC_PATH"
    if os.environ.get(env_var) and Path(os.environ[env_var]).is_file():
        return Path(os.environ[env_var])
    env_dir = os.environ.get("KLAWPE_DATA_DIR")
    if env_dir and (Path(env_dir) / filename).is_file():
        return Path(env_dir) / filename
    candidates = [
        REPO_ROOT / "data" / filename,
        REPO_ROOT.parent / "KlawPe" / "data" / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return REPO_ROOT / "data" / filename


@dataclass(frozen=True)
class ColdMetrics:
    threshold_c: float
    wrf_positive_rate: float
    pred_positive_rate: float
    accuracy: float
    precision: float
    recall: float
    f1: float


def bilinear_gfs_to_wrf(
    x_gfs: np.ndarray,
    static: dict[str, np.ndarray],
) -> np.ndarray:
    """Interpolación bilineal espacial desde GFS (N, 17, 13, 4) hacia WRF (N, 70, 35, 4).

    GFS fila 0 = Norte (lat descendente); WRF fila 0 = Sur (lat ascendente).
    """
    lat_g_asc = static["gfs_lats"][::-1]
    x_south_north = x_gfs[:, ::-1, :, :]
    lon_g = static["gfs_lons"]

    fi = np.interp(static["wrf_lats"], lat_g_asc, np.arange(len(lat_g_asc), dtype=np.float64))
    fj = np.interp(static["wrf_lons"], lon_g, np.arange(len(lon_g), dtype=np.float64))

    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g_asc) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(lon_g) - 2)
    di = (fi - i0)[None, :, None, None].astype(np.float32)
    dj = (fj - j0)[None, None, :, None].astype(np.float32)

    v00 = x_south_north[:, i0][:, :, j0]
    v01 = x_south_north[:, i0][:, :, j0 + 1]
    v10 = x_south_north[:, i0 + 1][:, :, j0]
    v11 = x_south_north[:, i0 + 1][:, :, j0 + 1]
    return ((v00 * (1.0 - dj) + v01 * dj) * (1.0 - di) + (v10 * (1.0 - dj) + v11 * dj) * di).astype(np.float32)


def compute_error_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    clim_rmse: np.ndarray | None = None,
) -> dict[str, Any]:
    """Calcula RMSE y MAE por variable (RH %, T K/C, U m/s, V m/s) y viento km/h."""
    if pred.shape != true.shape:
        raise ValueError(f"Formas incompatibles: pred {pred.shape} vs true {true.shape}")
    diff = pred.astype(np.float64) - true.astype(np.float64)
    rmse = np.sqrt(np.mean(diff ** 2, axis=(0, 1, 2)))
    mae = np.mean(np.abs(diff), axis=(0, 1, 2))

    w_pred_kmh = wind_uv_to_speed_kmh(pred[..., 2], pred[..., 3])
    w_true_kmh = wind_uv_to_speed_kmh(true[..., 2], true[..., 3])
    w_diff = w_pred_kmh.astype(np.float64) - w_true_kmh.astype(np.float64)

    out: dict[str, Any] = {
        "rmse_by_var": {v: round(float(rmse[i]), 4) for i, v in enumerate(VARS)},
        "mae_by_var": {v: round(float(mae[i]), 4) for i, v in enumerate(VARS)},
        "wind_speed_kmh": {
            "rmse": round(float(np.sqrt(np.mean(w_diff ** 2))), 4),
            "mae": round(float(np.mean(np.abs(w_diff))), 4),
        },
    }
    if clim_rmse is not None:
        skill = 1.0 - float(np.mean(rmse / np.maximum(clim_rmse, 1e-8)))
        out["kaggle_skill_score"] = round(skill, 4)
    return out


def compute_cold_detection_metrics(
    pred_k: np.ndarray,
    true_k: np.ndarray,
    thresholds_c: tuple[float, ...] = COLD_THRESHOLDS_C,
) -> list[dict[str, Any]]:
    """Evalúa detección binaria de condiciones frías (T < umbral °C) frente a referencia WRF."""
    pred_c = kelvin_to_celsius(pred_k)
    true_c = kelvin_to_celsius(true_k)
    results: list[dict[str, Any]] = []
    for thr in thresholds_c:
        y_true = true_c < thr
        y_pred = pred_c < thr
        tp = int(np.logical_and(y_true, y_pred).sum())
        fp = int(np.logical_and(~y_true, y_pred).sum())
        fn = int(np.logical_and(y_true, ~y_pred).sum())
        tn = int(np.logical_and(~y_true, ~y_pred).sum())
        total = tp + fp + fn + tn
        acc = (tp + tn) / total if total else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        results.append(
            asdict(
                ColdMetrics(
                    threshold_c=float(thr),
                    wrf_positive_rate=round(float(y_true.mean()), 4),
                    pred_positive_rate=round(float(y_pred.mean()), 4),
                    accuracy=round(float(acc), 4),
                    precision=round(float(prec), 4),
                    recall=round(float(rec), 4),
                    f1=round(float(f1), 4),
                )
            )
        )
    return results


def _extract_two_obra_series(
    *,
    out_dir: Path,
    static: dict[str, np.ndarray],
    t_eval: np.ndarray,
    gfs_bilinear: np.ndarray,
    wrf_true: np.ndarray,
    klawpe_pred: np.ndarray | None,
    obras: tuple[tuple[str, float, float], ...] = DEFAULT_OBRAS,
) -> tuple[dict[str, Any], list[str]]:
    """Extrae series temporales en las mismas celdas 3 km y exporta JSON/CSV reutilizables para P1/P2."""
    stamps_utc = parse_times(t_eval)
    stamps_lima = [dt.astimezone(LIMA_TZ) for dt in stamps_utc]
    out_dir.mkdir(parents=True, exist_ok=True)
    reusable_files: list[str] = []

    series_payload: dict[str, Any] = {
        "has_klawpe_predictions": klawpe_pred is not None,
        "obras": [],
    }
    csv_rows: list[dict[str, Any]] = []

    for label, lat, lon in obras:
        row_idx, col_idx = point_index(static["wrf_lats"], static["wrf_lons"], lat, lon)
        elev_m = float(static["dem"][row_idx, col_idx])
        cell_lat = float(static["wrf_lats"][row_idx])
        cell_lon = float(static["wrf_lons"][col_idx])

        t_gfs_c = kelvin_to_celsius(gfs_bilinear[:, row_idx, col_idx, 1])
        t_wrf_c = kelvin_to_celsius(wrf_true[:, row_idx, col_idx, 1])
        rh_gfs = gfs_bilinear[:, row_idx, col_idx, 0]
        rh_wrf = wrf_true[:, row_idx, col_idx, 0]
        w_gfs = wind_uv_to_speed_kmh(gfs_bilinear[:, row_idx, col_idx, 2], gfs_bilinear[:, row_idx, col_idx, 3])
        w_wrf = wind_uv_to_speed_kmh(wrf_true[:, row_idx, col_idx, 2], wrf_true[:, row_idx, col_idx, 3])

        t_klawpe_c = kelvin_to_celsius(klawpe_pred[:, row_idx, col_idx, 1]) if klawpe_pred is not None else None
        rh_klawpe = klawpe_pred[:, row_idx, col_idx, 0] if klawpe_pred is not None else None
        w_klawpe = (
            wind_uv_to_speed_kmh(klawpe_pred[:, row_idx, col_idx, 2], klawpe_pred[:, row_idx, col_idx, 3])
            if klawpe_pred is not None
            else None
        )

        points: list[dict[str, Any]] = []
        for idx, (ts_utc, dt_lima) in enumerate(zip(t_eval, stamps_lima)):
            pt: dict[str, Any] = {
                "timestamp_utc": str(ts_utc),
                "datetime_lima": dt_lima.isoformat(),
                "gfs_t_c": round(float(t_gfs_c[idx]), 3),
                "wrf_t_c": round(float(t_wrf_c[idx]), 3),
                "gfs_rh_pct": round(float(rh_gfs[idx]), 2),
                "wrf_rh_pct": round(float(rh_wrf[idx]), 2),
                "gfs_w_kmh": round(float(w_gfs[idx]), 2),
                "wrf_w_kmh": round(float(w_wrf[idx]), 2),
            }
            if t_klawpe_c is not None and rh_klawpe is not None and w_klawpe is not None:
                pt["klawpe_t_c"] = round(float(t_klawpe_c[idx]), 3)
                pt["klawpe_rh_pct"] = round(float(rh_klawpe[idx]), 2)
                pt["klawpe_w_kmh"] = round(float(w_klawpe[idx]), 2)
            points.append(pt)
            csv_rows.append({"obra": label, "row": row_idx, "col": col_idx, "elev_m": round(elev_m, 1), **pt})

        series_payload["obras"].append(
            {
                "name": label,
                "requested": {"lat": lat, "lon": lon},
                "cell": {"row": row_idx, "col": col_idx, "lat": cell_lat, "lon": cell_lon, "grid_elevation_m": round(elev_m, 1)},
                "summary": {
                    "gfs_t_rmse_c": round(float(np.sqrt(np.mean((t_gfs_c - t_wrf_c) ** 2))), 4),
                    "klawpe_t_rmse_c": (
                        round(float(np.sqrt(np.mean((t_klawpe_c - t_wrf_c) ** 2))), 4)
                        if t_klawpe_c is not None
                        else None
                    ),
                },
                "points": points,
            }
        )

    json_path = out_dir / "comparacion_dos_obras.json"
    json_path.write_text(json.dumps(series_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    reusable_files.append(str(json_path))

    csv_path = out_dir / "comparacion_dos_obras.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        reusable_files.append(str(csv_path))

    return series_payload, reusable_files


def _generate_figures(
    *,
    out_dir: Path,
    static: dict[str, np.ndarray],
    timestamp_utc: str,
    gfs_27km_slice: np.ndarray,
    gfs_interp_slice: np.ndarray,
    wrf_3km_slice: np.ndarray,
    klawpe_3km_slice: np.ndarray | None,
    metrics_summary: dict[str, Any],
    two_obra_series: dict[str, Any],
) -> tuple[list[str], list[str]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    reusable: list[str] = []

    wrf_lats, wrf_lons = static["wrf_lats"], static["wrf_lons"]
    d_wlat = float(abs(wrf_lats[1] - wrf_lats[0])) / 2.0
    d_wlon = float(abs(wrf_lons[1] - wrf_lons[0])) / 2.0
    wrf_ext = [
        float(wrf_lons.min()) - d_wlon,
        float(wrf_lons.max()) + d_wlon,
        float(wrf_lats.min()) - d_wlat,
        float(wrf_lats.max()) + d_wlat,
    ]
    gfs_lats, gfs_lons = static["gfs_lats"], static["gfs_lons"]
    d_glat = float(abs(gfs_lats[1] - gfs_lats[0])) / 2.0
    d_glon = float(abs(gfs_lons[1] - gfs_lons[0])) / 2.0
    gfs_ext = [
        float(gfs_lons.min()) - d_glon,
        float(gfs_lons.max()) + d_glon,
        float(gfs_lats.min()) - d_glat,
        float(gfs_lats.max()) + d_glat,
    ]

    t_gfs_27 = kelvin_to_celsius(gfs_27km_slice[..., 1])
    t_gfs_interp = kelvin_to_celsius(gfs_interp_slice[..., 1])
    t_wrf = kelvin_to_celsius(wrf_3km_slice[..., 1])
    t_klawpe = kelvin_to_celsius(klawpe_3km_slice[..., 1]) if klawpe_3km_slice is not None else None

    # Exportar snapshot espacial reutilizable en JSON para P1/P2 (sin inventar klawpe si no existe)
    snap_path = out_dir / "comparacion_espacial_snapshot.json"
    snap_payload: dict[str, Any] = {
        "timestamp_utc": str(timestamp_utc),
        "units": {"temperature": "C", "elevation": "m"},
        "has_klawpe_predictions": t_klawpe is not None,
        "wrf_lats": [round(float(v), 5) for v in wrf_lats],
        "wrf_lons": [round(float(v), 5) for v in wrf_lons],
        "dem_m": np.round(static["dem"], 1).tolist(),
        "t_gfs_interp_c": np.round(t_gfs_interp, 3).tolist(),
        "t_wrf_c": np.round(t_wrf, 3).tolist(),
        "diff_gfs_minus_wrf_c": np.round(t_gfs_interp - t_wrf, 3).tolist(),
    }
    if t_klawpe is not None:
        snap_payload["t_klawpe_c"] = np.round(t_klawpe, 3).tolist()
        snap_payload["diff_klawpe_minus_wrf_c"] = np.round(t_klawpe - t_wrf, 3).tolist()
    snap_path.write_text(json.dumps(snap_payload, ensure_ascii=False), encoding="utf-8")
    reusable.append(str(snap_path))

    # Figura 1: Comparación espacial GFS 27 km vs KlawPe 3 km vs WRF 3 km (misma escala/región/unidad)
    panels: list[tuple[str, np.ndarray, list[float], str]] = [
        ("GFS crudo (~27 km)\nDominio sinóptico 17×13", t_gfs_27, gfs_ext, "upper"),
        ("GFS bilineal sobre región WRF\n(27 km remuestreado)", t_gfs_interp, wrf_ext, "lower"),
    ]
    if t_klawpe is not None:
        panels.append(("KlawPe ML (3 km)\nDownscaling", t_klawpe, wrf_ext, "lower"))
    panels.append(("WRF referencia (3 km)\nSimulación oficial (no estación)", t_wrf, wrf_ext, "lower"))

    all_temps = [t_gfs_interp, t_wrf] + ([t_klawpe] if t_klawpe is not None else [])
    vmin = float(min(arr.min() for arr in all_temps))
    vmax = float(max(arr.max() for arr in all_temps))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 5.4), constrained_layout=True)
    for ax, (title, data, ext, origin) in zip(axes, panels):
        im = ax.imshow(data, origin=origin, extent=ext, cmap="coolwarm", vmin=vmin, vmax=vmax)
        ax.set_xlim(wrf_ext[0], wrf_ext[1])
        ax.set_ylim(wrf_ext[2], wrf_ext[3])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitud (°)")
        ax.set_ylabel("Latitud (°)")
    cbar = fig.colorbar(im, ax=axes, shrink=0.82)
    cbar.set_label("Temperatura del aire a 2 m (°C)")
    fig.suptitle(
        f"Comparación espacial de temperatura · {timestamp_utc} UTC (misma región, unidad °C y escala)",
        fontsize=11,
        fontweight="bold",
    )
    fig1_path = out_dir / "comparacion_espacial_27km_vs_3km.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)
    generated.append(str(fig1_path))

    # Figura 2: Diferencias de temperatura (°C) respecto a WRF 3 km en misma escala simétrica
    diff_panels = [("GFS bilineal − WRF (°C)", t_gfs_interp - t_wrf)]
    if t_klawpe is not None:
        diff_panels.append(("KlawPe ML − WRF (°C)", t_klawpe - t_wrf))
    abs_lim = float(max(np.abs(d).max() for _, d in diff_panels))
    abs_lim = max(abs_lim, 1.0)

    fig_d, axes_d = plt.subplots(
        1, len(diff_panels), figsize=(5.0 * len(diff_panels), 5.2), constrained_layout=True, squeeze=False
    )
    for ax, (title, d_arr) in zip(axes_d[0], diff_panels):
        im_d = ax.imshow(d_arr, origin="lower", extent=wrf_ext, cmap="RdBu_r", vmin=-abs_lim, vmax=abs_lim)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitud (°)")
        ax.set_ylabel("Latitud (°)")
    cbar_d = fig_d.colorbar(im_d, ax=axes_d[0], shrink=0.82)
    cbar_d.set_label("Error de temperatura ΔT (°C)")
    fig_d.suptitle(
        f"Diferencias espaciales respecto a WRF · {timestamp_utc} UTC",
        fontsize=11,
        fontweight="bold",
    )
    fig_diff_path = out_dir / "diferencia_temperatura_3km.png"
    fig_d.savefig(fig_diff_path, dpi=150)
    plt.close(fig_d)
    generated.append(str(fig_diff_path))

    # Figura 3: RMSE por variable entre modelos disponibles
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    x_pos = np.arange(len(VARS))
    width = 0.25
    series = [
        ("GFS bilineal", metrics_summary["gfs_bilinear"]["rmse_by_var"], "#d97706"),
        ("Climatología", metrics_summary["climatology"]["rmse_by_var"], "#6b7280"),
    ]
    if "klawpe" in metrics_summary:
        series.append(("KlawPe ML", metrics_summary["klawpe"]["rmse_by_var"], "#2d4a1e"))

    for idx, (label, vals, color) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2.0) * width
        bars = ax2.bar(x_pos + offset, [vals[v] for v in VARS], width=width, label=label, color=color)
        for bar in bars:
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.25,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_xticks(x_pos, ["RH (%)", "T (K / °C)", "U (m/s)", "V (m/s)"])
    ax2.set_ylabel("RMSE en split temporal")
    ax2.set_title("RMSE por variable respecto a referencia WRF (3 km)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    fig2_path = out_dir / "rmse_por_variable_validacion.png"
    fig2.savefig(fig2_path, dpi=150)
    plt.close(fig2)
    generated.append(str(fig2_path))

    # Figura 4: Series temporales comparadas para dos obras representativas
    obras_list = two_obra_series.get("obras", [])
    if obras_list:
        fig_s, axes_s = plt.subplots(
            len(obras_list), 1, figsize=(10.0, 3.6 * len(obras_list)), constrained_layout=True, sharex=True, squeeze=False
        )
        for ax, obra in zip(axes_s[:, 0], obras_list):
            pts = obra["points"]
            x_idx = np.arange(len(pts))
            ax.plot(x_idx, [p["wrf_t_c"] for p in pts], label="WRF 3 km (ref)", color="#1d4ed8", linewidth=1.6)
            ax.plot(x_idx, [p["gfs_t_c"] for p in pts], label="GFS bilineal (27 km)", color="#d97706", linestyle="--", linewidth=1.2)
            if two_obra_series.get("has_klawpe_predictions"):
                ax.plot(x_idx, [p["klawpe_t_c"] for p in pts], label="KlawPe ML (3 km)", color="#15803d", linewidth=1.5)
            ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
            ax.set_ylabel("T (°C)")
            ax.set_title(
                f"{obra['name']} · celda ({obra['cell']['row']}, {obra['cell']['col']}) · {obra['cell']['grid_elevation_m']} m",
                fontsize=10,
            )
            ax.grid(alpha=0.25)
            ax.legend(loc="upper right", fontsize=8)
        axes_s[-1, 0].set_xlabel("Horas dentro del split de validación")
        fig_s.suptitle("Comparación horaria de temperatura en dos obras de distinta altitud", fontsize=11, fontweight="bold")
        fig_series_path = out_dir / "comparacion_series_dos_obras.png"
        fig_s.savefig(fig_series_path, dpi=150)
        plt.close(fig_s)
        generated.append(str(fig_series_path))

    return generated, reusable


def run_scientific_evaluation(
    *,
    train_npz: Path,
    static_npz: Path,
    out_dir: Path,
    val_start: str = "2024061600",
    embargo_hours: int = 24,
    config_path: Path | None = None,
    weights_path: Path | None = None,
    norm_path: Path | None = None,
    device: str = "cpu",
    max_val_hours: int | None = None,
) -> dict[str, Any]:
    static = load_static(static_npz)
    with np.load(train_npz, allow_pickle=False) as tr:
        x_all = tr["X"].astype(np.float32)
        y_all = tr["Y"].astype(np.float32)
        t_all = tr["times"].astype(str)

    val_mask = t_all >= val_start
    stamps_all = parse_times(t_all)
    val_start_dt = parse_times([val_start])[0]

    trn_cutoff_dt = val_start_dt - timedelta(hours=embargo_hours)
    trn_mask = np.array([dt < trn_cutoff_dt for dt in stamps_all], dtype=bool)
    if not trn_mask.any() or not val_mask.any():
        raise ValueError("Split temporal inválido: train o validación quedaron vacíos")

    hours_trn = np.array([int(t[-2:]) for t in t_all[trn_mask]], dtype=np.int64)
    clim_trn = np.stack([y_all[trn_mask][hours_trn == h].mean(axis=0) for h in range(24)], axis=0)

    x_val = x_all[val_mask]
    y_val = y_all[val_mask]
    t_val = t_all[val_mask]
    if max_val_hours is not None:
        x_val = x_val[:max_val_hours]
        y_val = y_val[:max_val_hours]
        t_val = t_val[:max_val_hours]

    registry = ModelRegistry()
    klawpe_bundle = None
    klawpe_status: dict[str, Any] = {"available": False, "reason": "Sin checkpoint definitivo configurado"}
    if weights_path is not None or config_path is not None:
        cfg = registry.load_config(config_path)
        if weights_path is not None:
            cfg = cfg.with_overrides(weights_path=weights_path)
        if norm_path is not None:
            cfg = cfg.with_overrides(normalization_path=norm_path)
        cfg = cfg.with_overrides(static_path=static_npz)
        avail = registry.check_availability(cfg, static_override=static)
        if avail.available:
            klawpe_bundle = registry.load_bundle(cfg, device=device, static_override=static)
            klawpe_status = {"available": True, "provenance": klawpe_bundle.provenance}
        else:
            klawpe_status = {"available": False, "reason": avail.reason}

    eval_indices = np.arange(len(t_val))
    klawpe_pred: np.ndarray | None = None
    klawpe_time_s: float | None = None
    if klawpe_bundle is not None:
        terrain_features = compute_terrain_features(
            static["dem"],
            wrf_lats=static["wrf_lats"],
            wrf_lons=static["wrf_lons"],
        )
        t0 = time.perf_counter()
        klawpe_pred, ts_klawpe = klawpe_bundle.predictor.predict(
            x_val,
            t_val,
            terrain_features=terrain_features,
            strict=True,
        )
        klawpe_time_s = round(time.perf_counter() - t0, 4)
        pos_val = {str(t): i for i, t in enumerate(t_val)}
        eval_indices = np.array([pos_val[str(t)] for t in ts_klawpe], dtype=np.int64)

    x_eval = x_val[eval_indices]
    y_eval = y_val[eval_indices]
    t_eval = t_val[eval_indices]

    t_b0 = time.perf_counter()
    gfs_bilinear = bilinear_gfs_to_wrf(x_eval, static)
    gfs_bilinear_time_s = round(time.perf_counter() - t_b0, 4)

    hours_eval = np.array([int(t[-2:]) for t in t_eval], dtype=np.int64)
    clim_pred = clim_trn[hours_eval]
    clim_rmse_vec = np.sqrt(np.mean((clim_pred.astype(np.float64) - y_eval.astype(np.float64)) ** 2, axis=(0, 1, 2)))

    metrics: dict[str, Any] = {
        "climatology": {
            **compute_error_metrics(clim_pred, y_eval, clim_rmse=clim_rmse_vec),
            "cold_detection": compute_cold_detection_metrics(clim_pred[..., 1], y_eval[..., 1]),
        },
        "gfs_bilinear": {
            **compute_error_metrics(gfs_bilinear, y_eval, clim_rmse=clim_rmse_vec),
            "cold_detection": compute_cold_detection_metrics(gfs_bilinear[..., 1], y_eval[..., 1]),
            "inference_seconds_total": gfs_bilinear_time_s,
        },
    }
    if klawpe_pred is not None:
        metrics["klawpe"] = {
            **compute_error_metrics(klawpe_pred, y_eval, clim_rmse=clim_rmse_vec),
            "cold_detection": compute_cold_detection_metrics(klawpe_pred[..., 1], y_eval[..., 1]),
            "inference_seconds_total": klawpe_time_s,
            "inference_seconds_per_24h": round(float(klawpe_time_s) * 24.0 / len(t_eval), 4),
        }

    two_obra_series, obra_files = _extract_two_obra_series(
        out_dir=out_dir,
        static=static,
        t_eval=t_eval,
        gfs_bilinear=gfs_bilinear,
        wrf_true=y_eval,
        klawpe_pred=klawpe_pred,
    )

    sample_idx = int(np.argmin(y_eval[..., 1].mean(axis=(1, 2))))
    figures, snap_files = _generate_figures(
        out_dir=out_dir,
        static=static,
        timestamp_utc=str(t_eval[sample_idx]),
        gfs_27km_slice=x_eval[sample_idx],
        gfs_interp_slice=gfs_bilinear[sample_idx],
        wrf_3km_slice=y_eval[sample_idx],
        klawpe_3km_slice=klawpe_pred[sample_idx] if klawpe_pred is not None else None,
        metrics_summary=metrics,
        two_obra_series=two_obra_series,
    )

    report = {
        "validation_split": {
            "val_start_utc": val_start,
            "embargo_hours": embargo_hours,
            "train_hours_for_climatology": int(trn_mask.sum()),
            "evaluated_hours": int(len(t_eval)),
            "evaluated_range_utc": [str(t_eval[0]), str(t_eval[-1])],
            "sample_instant_utc": str(t_eval[sample_idx]),
        },
        "klawpe_status": klawpe_status,
        "metrics": metrics,
        "two_obras_summary": [
            {"name": o["name"], "cell": o["cell"], "summary": o["summary"]}
            for o in two_obra_series["obras"]
        ],
        "figures": figures,
        "reusable_data_files": obra_files + snap_files,
        "scientific_disclaimers": [
            "WRF es la salida de simulación numérica de 3 km del dataset oficial, NO mediciones de estación meteorológica.",
            "El modelo estima variables meteorológicas (RH, T, U, V); NO predice directamente daños o fisuras en el concreto.",
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "scientific_validation_report.json"
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluación científica reproducible GFS vs KlawPe vs WRF")
    parser.add_argument("--train-npz", default=None, help="Ruta a train.npz (o env KLAWPE_TRAIN_PATH / KLAWPE_DATA_DIR)")
    parser.add_argument("--static-npz", default=None, help="Ruta a static.npz (o env KLAWPE_STATIC_PATH / KLAWPE_DATA_DIR)")
    parser.add_argument("--out-dir", default=str(ML_ROOT / "validation" / "reports"))
    parser.add_argument("--val-start", default="2024061600")
    parser.add_argument("--embargo-hours", type=int, default=24)
    parser.add_argument("--config", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--norm", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-val-hours", type=int, default=None)
    args = parser.parse_args(argv)

    train_path = Path(args.train_npz) if args.train_npz else resolve_default_data_file("train.npz")
    static_path = Path(args.static_npz) if args.static_npz else resolve_default_data_file("static.npz")

    report = run_scientific_evaluation(
        train_npz=train_path,
        static_npz=static_path,
        out_dir=Path(args.out_dir),
        val_start=args.val_start,
        embargo_hours=args.embargo_hours,
        config_path=Path(args.config) if args.config else None,
        weights_path=Path(args.weights) if args.weights else None,
        norm_path=Path(args.norm) if args.norm else None,
        device=args.device,
        max_val_hours=args.max_val_hours,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
