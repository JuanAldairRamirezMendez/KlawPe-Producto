from backend.domain.analysis_service import (
    DEFAULT_TH,
    DayData,
    HourBase,
    Obra,
    analyze_day,
    evap_rate,
    validate_obra,
    verdict,
)


def _day(date: str, temp: float) -> DayData:
    local = [HourBase(t=temp, rh=60, w=10) for _ in range(24)]
    gfs = [HourBase(t=temp + 1, rh=55, w=8) for _ in range(24)]
    return DayData(date=date, local=local, gfs=gfs)


def test_evap_rate_positive():
    assert evap_rate(20, 25, 60, 10) > 0


def test_evap_rate_zero_when_saturated():
    # t == mix y RH 100% ⇒ diferencia de potencias nula.
    assert evap_rate(20, 20, 100, 10) == 0.0


def test_analyze_day_returns_best_window():
    analysis = analyze_day(_day("2026-01-01", 15), 20)
    assert analysis.best is not None
    assert DEFAULT_TH.work_start <= analysis.best.start <= DEFAULT_TH.work_end - 2


def test_verdict_marks_cold_risk():
    analysis = analyze_day(_day("2026-01-01", 2), 20)
    assert analysis.best is not None
    v = verdict(analysis.rows, analysis.best.start, 3)
    assert v.level == 2
    assert v.cold == 2


def test_validate_obra_ok_and_errors():
    ok = Obra(
        id="1", name="Obra", location="Huaraz", lat="-9.53", lng="-77.52",
        alt="3120", element="Losa", mix=20, notes="",
    )
    assert validate_obra(ok) == {}

    bad = Obra(
        id="2", name="", location="Huaraz", lat="999", lng="0",
        alt="9999", element="Losa", mix=50, notes="",
    )
    assert set(validate_obra(bad)) == {"name", "lat", "alt", "mix"}
