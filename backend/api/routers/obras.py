from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List

from backend.domain.obra_repository import obra_repository
from backend.domain.analysis_service import validate_obra, Obra as ObraModel


router = APIRouter(prefix="/obras", tags=["obras"])


# ─── Pydantic models para request/response ──────────────────────────
class ObraCreate(BaseModel):
    id: Optional[str] = Field(None, min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=100)
    location: str = Field(..., min_length=1, max_length=200)
    lat: str = Field(..., pattern=r"^-?\d+(\.\d+)?$")
    lng: str = Field(..., pattern=r"^-?\d+(\.\d+)?$")
    alt: str = Field(..., pattern=r"^\d+(\.\d+)?$")
    element: str = Field(..., pattern=r"^(Losa|Columna|Viga|Vereda)$")
    mix: float = Field(..., ge=-5, le=45)
    notes: str = ""


class ObraUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    location: Optional[str] = Field(None, min_length=1, max_length=200)
    lat: Optional[str] = Field(None, pattern=r"^-?\d+(\.\d+)?$")
    lng: Optional[str] = Field(None, pattern=r"^-?\d+(\.\d+)?$")
    alt: Optional[str] = Field(None, pattern=r"^\d+(\.\d+)?$")
    element: Optional[str] = Field(None, pattern=r"^(Losa|Columna|Viga|Vereda)$")
    mix: Optional[float] = Field(None, ge=-5, le=45)
    notes: Optional[str] = None


class ObraResponse(BaseModel):
    id: str
    name: str
    location: str
    lat: str
    lng: str
    alt: str
    element: str
    mix: float
    notes: str
    createdAt: str
    updatedAt: str


class ObraListResponse(BaseModel):
    obras: List[ObraResponse]
    total: int


# ─── Helpers de validación ─────────────────────────────────────────
def _to_obra_model(data: dict) -> ObraModel:
    """Convierte dict API a ObraModel para validate_obra."""
    return ObraModel(
        id=data.get("id", ""),
        name=data.get("name", ""),
        location=data.get("location", ""),
        lat=data.get("lat", ""),
        lng=data.get("lng", ""),
        alt=data.get("alt", ""),
        element=data.get("element", ""),
        mix=data.get("mix", 20),
        notes=data.get("notes", ""),
    )


def _validate_or_raise(data: dict) -> None:
    """Valida obra y lanza HTTPException 422 si hay errores."""
    model = _to_obra_model(data)
    errors = validate_obra(model)
    if errors:
        raise HTTPException(status_code=422, detail=errors)


# ─── Endpoints ─────────────────────────────────────────────────────
@router.get("", response_model=ObraListResponse)
async def list_obras():
    """GET /api/obras - Lista todas las obras registradas"""
    obras = obra_repository.list_all()
    return ObraListResponse(obras=obras, total=len(obras))


@router.get("/{obra_id}", response_model=ObraResponse)
async def get_obra(obra_id: str):
    """GET /api/obras/{obra_id} - Obtiene una obra por ID"""
    obra = obra_repository.get(obra_id)
    if not obra:
        raise HTTPException(status_code=404, detail="Obra no encontrada")
    return obra


@router.post("", response_model=ObraResponse, status_code=201)
async def create_obra(obra: ObraCreate):
    """POST /api/obras - Registra una nueva obra"""
    data = obra.model_dump()
    _validate_or_raise(data)
    
    created = obra_repository.create(data)
    return created


@router.put("/{obra_id}", response_model=ObraResponse)
async def update_obra(obra_id: str, obra: ObraUpdate):
    """PUT /api/obras/{obra_id} - Actualiza una obra existente"""
    # Verificar que existe
    existing = obra_repository.get(obra_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Obra no encontrada")
    
    # Mezclar datos para validación
    update_data = obra.model_dump(exclude_unset=True)
    merged = {**existing, **update_data}
    _validate_or_raise(merged)
    
    updated = obra_repository.update(obra_id, update_data)
    if not updated:
        raise HTTPException(status_code=404, detail="Obra no encontrada")
    return updated


@router.delete("/{obra_id}", status_code=204)
async def delete_obra(obra_id: str):
    """DELETE /api/obras/{obra_id} - Elimina una obra"""
    deleted = obra_repository.delete(obra_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Obra no encontrada")
    return None