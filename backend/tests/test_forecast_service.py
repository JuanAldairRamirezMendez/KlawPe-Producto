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
        return _make_days(dates, 10.0), "live"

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
        return _make_days(dates, 10.0), "live"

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


def test_gfs_grid_fetch_is_shared_for_concurrent_requests():
    service = _service()
    calls = {"count": 0}

    async def fake_download(_client):
        calls["count"] += 1
        return {"times": ["2026120900"]}

    service._download_gfs_grid_17x13 = fake_download  # type: ignore[assignment]

    async def fetch_twice():
        return await asyncio.gather(
            service._fetch_gfs_grid_17x13(None),
            service._fetch_gfs_grid_17x13(None),
        )

    first, second = asyncio.run(fetch_twice())

    assert first is second
    assert calls["count"] == 1


def test_attach_gfs_days_preserves_separate_series():
    service = _service()
    dates = service._today_dates()
    local_days = _make_days(dates, 12.0)
    gfs_days = _make_days(dates, 4.0)

    combined = service._attach_gfs_days(local_days, gfs_days)

    assert combined[0].local[0].t == 12.0
    assert combined[0].gfs[0].t == 4.0


def test_forecast_with_ml_downscaling_orchestration():
    import unittest.mock

    import numpy as np

    # Setup mock ML service
    ml_mock = unittest.mock.MagicMock()
    ml_mock.available = True
    ml_mock.model_version = "aire-test-v1"
    ml_mock.static = {
        "wrf_lats": np.array([-10.0, -9.0]),
        "wrf_lons": np.array([-78.0, -77.0]),
        "gfs_lats": np.array([-9.0, -10.0]),
        "gfs_lons": np.array([-78.0, -77.0]),
    }
    # Predict returns 72 points
    ml_mock.predict.return_value = [
        {"h": h % 24, "t": 15.0, "rh": 50.0, "w": 10.0} for h in range(72)
    ]

    service = ForecastService(cache=InMemoryCache(), ml_service=ml_mock)
    service.enable_ml_grid = True

    # Mock Open-Meteo responses
    async def mock_get(url, **kwargs):
        import urllib.parse

        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        lats = qs.get("latitude", [""])[0].split(",")
        n = len(lats)

        payload = {
            "hourly": {
                "time": [f"2026-12-08T{h:02d}:00" for h in range(96)],
                "temperature_2m": [10.0] * 96,
                "relative_humidity_2m": [80.0] * 96,
                "wind_speed_10m": [5.0] * 96,
                "wind_u_component_10m": [1.0] * 96,
                "wind_v_component_10m": [1.0] * 96,
            }
        }
        m = unittest.mock.MagicMock()
        m.status_code = 200
        if n > 1:
            m.json.return_value = [payload] * n
        else:
            m.json.return_value = payload
        m.raise_for_status = unittest.mock.MagicMock()
        return m

    with unittest.mock.patch("httpx.AsyncClient.get", side_effect=mock_get):
        req = ForecastRequest(lat=-9.5, lng=-77.5, alt=3000, mix=20)
        resp = asyncio.run(service.get(req))

        assert resp.status == "ml"
        assert "Modelo AIRE (aire-test-v1)" in resp.source_local
        assert resp.days[0].local[0].t == 15.0
        assert resp.days[0].gfs[0].t == 10.0
        assert ml_mock.predict.called
