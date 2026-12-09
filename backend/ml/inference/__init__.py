"""Capa de inferencia, validación de datos y extracción geográfica para Vaciado Andino."""
from .aire_adapter import AirePredictor
from .contracts import CHANNELS, GFS_SHAPE, LIMA_TZ, WRF_SHAPE, WeatherPredictor, load_static, parse_times
from .convlstm_adapter import ConvLSTMPredictor, OnnxWeatherPredictor
from .grid_builder import (
    BuiltGFSInput,
    build_physical_gfs_tensor,
    build_temporal_windows,
    build_terrain_tensor,
    canonicalize_gfs_axes,
    celsius_to_kelvin,
    kelvin_to_celsius,
    normalize_gfs_windows,
    validate_physical_x,
    wind_speed_dir_to_uv,
    wind_uv_to_speed_kmh,
)
from .point_extractor import (
    extract_point_series,
    group_rows_by_lima_day,
    point_index,
    to_p2_hour_points,
    validate_y,
)
from .service import ConvLSTMInferenceService
from .starter_adapter import StarterPredictor

__all__ = [
    "AirePredictor",
    "BuiltGFSInput",
    "CHANNELS",
    "ConvLSTMInferenceService",
    "ConvLSTMPredictor",
    "GFS_SHAPE",
    "LIMA_TZ",
    "OnnxWeatherPredictor",
    "StarterPredictor",
    "WRF_SHAPE",
    "WeatherPredictor",
    "build_physical_gfs_tensor",
    "build_temporal_windows",
    "build_terrain_tensor",
    "canonicalize_gfs_axes",
    "celsius_to_kelvin",
    "extract_point_series",
    "group_rows_by_lima_day",
    "kelvin_to_celsius",
    "load_static",
    "normalize_gfs_windows",
    "parse_times",
    "point_index",
    "to_p2_hour_points",
    "validate_physical_x",
    "validate_y",
    "wind_speed_dir_to_uv",
    "wind_uv_to_speed_kmh",
]
