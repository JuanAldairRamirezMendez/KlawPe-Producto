import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api.schemas import ForecastDay, ForecastResponse, HourPoint
from backend.api.routers import forecast as forecast_router


client = TestClient(app)


def _fake_response() -> ForecastResponse:
    days = []
    for i, date in enumerate(["2026-01-01", "2026-01-02", "2026-01-03"]):
        local = [HourPoint(h=h, t=12 + i + h * 0.1, rh=60, w=5) for h in range(24)]
        gfs = [HourPoint(h=h, t=13 + i + h * 0.1, rh=55, w=4) for h in range(24)]
        days.append(ForecastDay(date=date, local=local, gfs=gfs))
    return ForecastResponse(
        days=days,
        issued_at="2026-01-01T00:00:00-05:00",
        status="live",
        source_local="test",
        source_gfs="test",
    )


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_forecast_rejects_invalid_with_422():
    r = client.post("/api/forecast", json={"lat": 999, "lng": 0, "alt": 100, "mix": 20})
    assert r.status_code == 422


def test_export_rejects_invalid_with_422():
    r = client.get(
        "/api/forecast/export", params={"lat": 999, "lng": 0, "alt": 100, "mix": 20}
    )
    assert r.status_code == 422


def test_forecast_contract_requires_three_complete_days():
    response = _fake_response()
    payload = response.model_dump()

    with pytest.raises(ValidationError):
        ForecastResponse(**{**payload, "days": response.days[:2]})

    with pytest.raises(ValidationError):
        ForecastDay(
            date=response.days[0].date,
            local=response.days[0].local[:-1],
            gfs=response.days[0].gfs,
        )


def test_export_returns_pdf(monkeypatch):
    async def fake_get(_req):
        return _fake_response()

    monkeypatch.setattr(forecast_router.forecast_service, "get", fake_get)
    r = client.get(
        "/api/forecast/export",
        params={"lat": -9.5, "lng": -77.5, "alt": 3000, "mix": 20},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:4] == b"%PDF"


def test_obras_crud():
    payload = {
        "id": "obra-qa-estable",
        "name": "Obra QA",
        "location": "Lima",
        "lat": "-12.0464",
        "lng": "-77.0428",
        "alt": "154",
        "element": "Losa",
        "mix": 20,
        "notes": "test",
    }
    created = client.post("/api/obras", json=payload)
    assert created.status_code == 201, created.text
    obra_id = created.json()["id"]
    assert obra_id == payload["id"]

    assert client.get(f"/api/obras/{obra_id}").status_code == 200
    assert client.get("/api/obras").json()["total"] >= 1

    updated = client.put(f"/api/obras/{obra_id}", json={"mix": 22})
    assert updated.status_code == 200
    assert updated.json()["mix"] == 22

    assert client.delete(f"/api/obras/{obra_id}").status_code == 204
    assert client.get(f"/api/obras/{obra_id}").status_code == 404


def test_obras_rejects_invalid_with_422():
    r = client.post(
        "/api/obras",
        json={
            "name": "",
            "location": "Lima",
            "lat": "999",
            "lng": "0",
            "alt": "9999",
            "element": "Losa",
            "mix": 50,
        },
    )
    assert r.status_code == 422
