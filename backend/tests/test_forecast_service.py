import asyncio

from backend.api.schemas import ForecastDay, ForecastRequest, HourPoint
from backend.domain.forecast_service import ForecastService
from backend.infrastructure.cache import InMemoryCache


def _make_days(dates, base_t: float):
    days = []
    for i, date in enumerate(dates):
        local = [
            HourPoint(h=h, t=base_t + i + h * 0.1, rh=60, w=5)
            for h in range(24)
        ]
        gfs = [
            HourPoint(h=h, t=base_t + i + h * 0.1 + 1, rh=55, w=4)
            for h in range(24)
        ]
        days.append(ForecastDay(date=date, local=local, gfs=gfs))
    return days


def _service() -> ForecastService:
    return ForecastService(InMemoryCache())


def test_days_are_distinct_and_dates_correct():
    service = _service()
    dates = service._today_dates()

    async def fake_fetch(_req):
        return _make_days(dates, 10.0)

    service._fetch_om = fake_fetch  # type: ignore[assignment]
    resp = asyncio.run(
        service.get(ForecastRequest(lat=-9.5, lng=-77.5, alt=3000, mix=20))
    )

    assert resp.status == "live"
    assert [d.date for d in resp.days] == dates
    temps0 = [h.t for h in resp.days[0].local]
    temps1 = [h.t for h in resp.days[1].local]
    temps2 = [h.t for h in resp.days[2].local]
    assert temps0 != temps1 != temps2


def test_second_call_is_cache_hit():
    service = _service()
    dates = service._today_dates()
    calls = {"n": 0}

    async def fake_fetch(_req):
        calls["n"] += 1
        return _make_days(dates, 10.0)

    service._fetch_om = fake_fetch  # type: ignore[assignment]
    req = ForecastRequest(lat=-9.5, lng=-77.5, alt=3000, mix=20)

    first = asyncio.run(service.get(req))
    second = asyncio.run(service.get(req))

    assert first.status == "live"
    assert second.status == "cache"
    assert calls["n"] == 1
    assert [d.date for d in second.days] == dates


def test_parse_days_slices_72_hours_into_three_days():
    service = _service()
    hourly = {
        "time": [f"2026-01-{d:02d}T{h:02d}:00" for d in (1, 2, 3) for h in range(24)],
        "temperature_2m": [d * 100 + h for d in (1, 2, 3) for h in range(24)],
        "relative_humidity_2m": [60] * 72,
        "wind_speed_10m": [5] * 72,
    }

    days = service._parse_days(hourly)

    assert len(days) == 3
    assert [d.date for d in days] == ["2026-01-01", "2026-01-02", "2026-01-03"]
    assert days[0].local[0].t == 100.0
    assert days[1].local[0].t == 200.0
    assert days[2].local[0].t == 300.0
    assert len(days[0].local) == 24
