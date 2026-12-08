import logging
from io import BytesIO

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.api.schemas import ForecastRequest, ForecastResponse
from backend.domain.analysis_service import DayData, HourBase, analyze_day
from backend.domain.forecast_service import ForecastService
from backend.domain.obra_repository import obra_repository
from backend.services.pdf_export import generate_forecast_pdf


logger = logging.getLogger("vaciado.api.forecast")

router = APIRouter(prefix="/forecast", tags=["forecast"])

# Sin argumentos: elige Redis si REDIS_URL está definido, sino InMemory.
forecast_service = ForecastService()


@router.post("", response_model=ForecastResponse)
async def get_forecast(req: ForecastRequest):
    """POST /api/forecast — pronóstico para vaciado de concreto."""
    try:
        return await forecast_service.get(req)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error generando pronóstico")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/export")
async def export_forecast_pdf(
    lat: float = Query(..., ge=-90, le=90, description="Latitud"),
    lng: float = Query(..., ge=-180, le=180, description="Longitud"),
    alt: float = Query(..., ge=0, le=6800, description="Altitud (m s.n.m.)"),
    mix: float = Query(20.0, ge=-5, le=45, description="Temperatura de mezcla (°C)"),
    obra_id: str | None = Query(None, description="ID de obra opcional para incluir datos"),
):
    """GET /api/forecast/export — PDF con reporte de 3 días para vaciado."""
    try:
        req = ForecastRequest(lat=lat, lng=lng, alt=alt, mix=mix)
        forecast = await forecast_service.get(req)

        obra_data = obra_repository.get(obra_id) if obra_id else None

        analyses = []
        for day in forecast.days:
            day_data = DayData(
                date=day.date,
                local=[HourBase(t=h.t, rh=h.rh, w=h.w) for h in day.local],
                gfs=[HourBase(t=h.t, rh=h.rh, w=h.w) for h in day.gfs],
            )
            analyses.append((day.date, analyze_day(day_data, mix)))

        pdf_bytes = generate_forecast_pdf(
            forecast=forecast,
            analyses=analyses,
            obra=obra_data,
            mix=mix,
        )

        return StreamingResponse(
            BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="vaciado-andino-{forecast.days[0].date}.pdf"'
                )
            },
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error generando PDF")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
