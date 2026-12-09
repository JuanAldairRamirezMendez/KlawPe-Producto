from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from datetime import datetime


# ─── Niveles y etiquetas ──────────────────────────────────────────────
Level = int  # 0 | 1 | 2

LEVEL_LABEL = ["FAVORABLE", "INTERMEDIO", "REVISAR"]
STATE_LABEL = ["CONDICIONES ESTABLES", "ATENCIÓN", "RIESGO"]
ELEMENTS = ["Losa", "Columna", "Viga", "Vereda"]


# ─── Umbrales por defecto (idénticos a TypeScript) ───────────────────
@dataclass(frozen=True)
class Thresholds:
    cold_rev: float = 5.0   # T aire por debajo: REVISAR
    cold_int: float = 8.0   # T aire por debajo: INTERMEDIO
    evap_int: float = 0.5   # kg/m²/h desde: INTERMEDIO
    evap_rev: float = 1.0   # kg/m²/h desde: REVISAR
    work_start: int = 6
    work_end: int = 18


DEFAULT_TH = Thresholds()


# ─── Estructuras de datos ────────────────────────────────────────────
@dataclass(frozen=True)
class HourBase:
    t: float   # temperatura °C
    rh: float  # humedad relativa %
    w: float   # viento km/h


@dataclass(frozen=True)
class DayData:
    date: str              # YYYY-MM-DD
    local: List[HourBase]  # 24 h
    gfs: List[HourBase]    # 24 h


@dataclass(frozen=True)
class Obra:
    id: str
    name: str
    location: str
    lat: str
    lng: str
    alt: str
    element: str
    mix: float
    notes: str


@dataclass(frozen=True)
class HourAnalysis:
    """Resultado del análisis por hora (equivale a Row en TS)."""
    h: int
    t: float
    rh: float
    w: float
    e: float
    cold: Level
    ev: Level
    level: Level
    gfs_t: float
    gfs_w: float


@dataclass(frozen=True)
class Win:
    """Ventana de 3 h candidata."""
    start: int
    end: int
    level: Level
    score: float
    e_avg: float
    t_min: float


@dataclass(frozen=True)
class DayAnalysis:
    """Resultado completo de analyze_day (equivale a Analysis en TS)."""
    rows: List[HourAnalysis]
    ranking: List[Win]
    best: Optional[Win]
    state: Level
    t_min: float
    t_max: float
    w_max: float
    w_max_hour: int
    rh_min: float
    night_min: float


@dataclass(frozen=True)
class Verdict:
    """Evaluación de un vaciado específico."""
    level: Level
    min_t: float
    max_e: float
    max_w: float
    cold: Level
    ev: Level


# ─── Utilidades ──────────────────────────────────────────────────────
def pad(h: int) -> str:
    return f"{h:02d}:00"


def fmt_alt(a: float | str) -> str:
    return f"{int(round(float(a))):,}".replace(",", "\u00a0")


def num(v: str) -> float | None:
    """Convierte string a float; None si inválido (equivale a NaN en TS)."""
    v = v.strip()
    if not v:
        return None
    try:
        n = float(v)
        return n if n == n else None  # NaN check
    except ValueError:
        return None


def validate_obra(o: Obra) -> Dict[str, str]:
    """Valida una obra; devuelve dict con errores (vacío si OK)."""
    errors: Dict[str, str] = {}
    if not o.name.strip():
        errors["name"] = "Ingrese el nombre de la obra."
    la = num(o.lat)
    lo = num(o.lng)
    al = num(o.alt)
    if la is None or not (-90 <= la <= 90):
        errors["lat"] = "Latitud entre −90 y 90."
    if lo is None or not (-180 <= lo <= 180):
        errors["lng"] = "Longitud entre −180 y 180."
    if al is None or not (0 <= al <= 6800):
        errors["alt"] = "Altitud entre 0 y 6 800 m."
    if not (isinstance(o.mix, (int, float)) and o.mix == o.mix and -5 <= o.mix <= 45):
        errors["mix"] = "Entre −5 y 45 °C."
    return errors


# ─── Ecuación de Uno ─────────────────────────────────────────────────
def evap_rate(mix: float, t: float, rh: float, w: float) -> float:
    """
    Ecuación de Uno. E en kg/m²/h; V en km/h.
    [VERIFICAR contra fuente técnica / nomograma ACI 305]
    """
    return max(
        0.0,
        5
        * (pow(mix + 18, 2.5) - (rh / 100) * pow(t + 18, 2.5))
        * (w + 4)
        * 1e-6,
    )


# ─── Análisis por hora ───────────────────────────────────────────────
def analyze_hour(
    h: int, t: float, rh: float, w: float, mix: float, th: Thresholds
) -> HourAnalysis:
    """Analiza una hora individual."""
    e = evap_rate(mix, t, rh, w)
    cold: Level = 0 if t >= th.cold_int else 1 if t >= th.cold_rev else 2
    ev: Level = 0 if e < th.evap_int else 1 if e < th.evap_rev else 2
    return HourAnalysis(
        h=h, t=t, rh=rh, w=w, e=e, cold=cold, ev=ev, level=max(cold, ev), gfs_t=0.0, gfs_w=0.0
    )


# ─── Análisis de día completo ────────────────────────────────────────
def analyze_day(
    day: DayData, mix_in: float, th: Thresholds = DEFAULT_TH, min_hour: int = 0
) -> DayAnalysis:
    """
    Analiza un día completo (24 h) y produce ranking de ventanas.
    Equivalente a analyzeDay en TypeScript.
    """
    mix = mix_in if mix_in == mix_in else 20.0  # NaN check

    # 1. Construir filas con análisis por hora
    rows: List[HourAnalysis] = []
    for h, (loc, gfs) in enumerate(zip(day.local, day.gfs)):
        e = evap_rate(mix, loc.t, loc.rh, loc.w)
        cold: Level = 0 if loc.t >= th.cold_int else 1 if loc.t >= th.cold_rev else 2
        ev: Level = 0 if e < th.evap_int else 1 if e < th.evap_rev else 2
        rows.append(
            HourAnalysis(
                h=h,
                t=loc.t,
                rh=loc.rh,
                w=loc.w,
                e=e,
                cold=cold,
                ev=ev,
                level=max(cold, ev),
                gfs_t=gfs.t,
                gfs_w=gfs.w,
            )
        )

    # 2. Generar ventanas de 3 h
    wins: List[Win] = []
    start_h = max(th.work_start, min_hour)
    for s in range(start_h, th.work_end - 1):  # s + 2 <= work_end
        if s + 2 > th.work_end:
            break
        w_slice = rows[s : s + 3]
        level = max(r.level for r in w_slice)
        score = sum(r.level for r in w_slice) * 100 + sum(r.e for r in w_slice)
        e_avg = sum(r.e for r in w_slice) / 3
        t_min = min(r.t for r in w_slice)
        wins.append(
            Win(start=s, end=s + 2, level=level, score=score, e_avg=e_avg, t_min=t_min)
        )

    # 3. Ordenar por score ascendente (mejor primero)
    wins.sort(key=lambda x: x.score)

    # 4. Ranking: top 5, separados al menos 3 h entre sí
    ranking: List[Win] = []
    for w in wins:
        if len(ranking) >= 5:
            break
        if all(abs(r.start - w.start) >= 3 for r in ranking):
            ranking.append(w)

    best = ranking[0] if ranking else None

    # 5. Estadísticas del día
    ts = [r.t for r in rows]
    ws = [r.w for r in rows]
    return DayAnalysis(
        rows=rows,
        ranking=ranking,
        best=best,
        state=best.level if best else 1,
        t_min=min(ts),
        t_max=max(ts),
        w_max=max(ws),
        w_max_hour=ws.index(max(ws)),
        rh_min=min(r.rh for r in rows),
        night_min=min(min(ts[18:]), min(ts[:1])),
    )


# ─── Veredicto para vaciado específico ───────────────────────────────
def verdict(rows: List[HourAnalysis], h: int, dur: int = 3) -> Verdict:
    """Evalúa un vaciado que inicia a la hora h con duración dur."""
    w_slice = rows[h : min(24, h + dur)]
    level = max(r.level for r in w_slice)
    min_t = min(r.t for r in w_slice)
    max_e = max(r.e for r in w_slice)
    max_w = max(r.w for r in w_slice)
    cold = max(r.cold for r in w_slice)
    ev = max(r.ev for r in w_slice)
    return Verdict(
        level=level, min_t=min_t, max_e=max_e, max_w=max_w, cold=cold, ev=ev
    )


# ─── Mejor ventana entre varios días ─────────────────────────────────
def best_across(
    days: List[DayData], mix: float, th: Thresholds = DEFAULT_TH, now_hour: int = 0
) -> Optional[Dict[str, Any]]:
    """
    Encuentra la mejor ventana entre 3 días.
    Retorna dict {day_idx, win} o None.
    """
    best_result: Optional[Dict[str, Any]] = None
    for i, day in enumerate(days):
        min_h = now_hour + 1 if i == 0 else 0
        analysis = analyze_day(day, mix, th, min_hour=min_h)
        if analysis.best:
            if not best_result or analysis.best.score < best_result["win"].score:
                best_result = {"day_idx": i, "win": analysis.best}
    return best_result