from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90, description="Latitud decimal")
    lng: float = Field(..., ge=-180, le=180, description="Longitud decimal")
    alt: float = Field(..., ge=0, le=6800, description="Altitud de la obra (m s.n.m.)")
    mix: float = Field(20.0, ge=-5, le=45, description="Temp. de mezcla (°C)")


class HourPoint(BaseModel):
    h: int = Field(..., ge=0, le=23, description="Hora local Lima (0-23)")
    t: float = Field(..., description="Temperatura (°C)")
    rh: float = Field(..., ge=0, le=100, description="Humedad relativa (%)")
    w: float = Field(..., ge=0, description="Velocidad viento (km/h)")


class ForecastDay(BaseModel):
    date: str = Field(..., description="Fecha YYYY-MM-DD")
    local: list[HourPoint]  # 24 h — ConvLSTM o fallback
    gfs: list[HourPoint]  # 24 h — GFS crudo


class ForecastResponse(BaseModel):
    days: list[ForecastDay]  # siempre 3 días
    issued_at: str
    status: str = Field(
        ..., pattern=r"^(live|cache|ml|fallback|demo)$"
    )
    source_local: str
    source_gfs: str