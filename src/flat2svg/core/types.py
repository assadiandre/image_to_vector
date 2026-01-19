"""Data classes and type definitions for the pipeline."""

from dataclasses import dataclass, field
from typing import Literal
import numpy as np


@dataclass
class ColorMask:
    """A binary mask for a single color region."""

    color: tuple[int, int, int]  # RGB
    mask: np.ndarray  # Binary mask (0/255)
    area: int  # Total pixel area
    z_order: int = 0  # Layer ordering (lower = back)


@dataclass
class VectorPath:
    """A vectorized path with color information."""

    path_data: list[str]  # SVG path 'd' attributes
    color: tuple[int, int, int]  # RGB
    area: int  # Original pixel area
    z_order: int = 0  # Layer ordering


@dataclass
class PipelineResult:
    """Result from the complete pipeline."""

    svg: str  # Final SVG string
    palette: list[tuple[int, int, int]]  # Colors used
    path_count: int  # Number of paths generated
    original_size: tuple[int, int]  # (width, height)


@dataclass
class PreprocessConfig:
    """Configuration for preprocessing stage."""

    denoise: bool = True
    denoise_strength: int = 10
    upscale_threshold: int = 256
    upscale_factor: float = 2.0
    background_color: tuple[int, int, int] | None = (255, 255, 255)
    morphological_cleanup: bool = False
    kernel_size: int = 3


@dataclass
class QuantizeConfig:
    """Configuration for color quantization stage."""

    n_colors: int | None = None  # None = auto-detect
    method: Literal["kmeans", "auto"] = "kmeans"
    color_space: Literal["rgb", "lab"] = "lab"
    max_colors: int = 32
    min_colors: int = 2
    random_state: int = 42


@dataclass
class ExtractConfig:
    """Configuration for mask extraction stage."""

    min_area: int = 10
    morphological_cleanup: bool = True
    kernel_size: int = 3


@dataclass
class VectorizeConfig:
    """Configuration for vectorization stage."""

    mode: str = "spline"  # spline, polygon
    filter_speckle: int = 4
    corner_threshold: float = 60.0
    length_threshold: float = 4.0
    splice_threshold: float = 45.0
    path_precision: int = 8
    max_iterations: int = 10


@dataclass
class OptimizeConfig:
    """Configuration for path optimization stage."""

    simplify: float = 1.0  # Simplification factor
    smoothness: float = 1.0  # Curve smoothness
    merge_paths: bool = True
    decimal_places: int = 2


@dataclass
class SVGConfig:
    """Configuration for SVG generation stage."""

    pretty: bool = False
    include_metadata: bool = True
    viewbox_padding: int = 0
    decimal_places: int = 2


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    quantize: QuantizeConfig = field(default_factory=QuantizeConfig)
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    vectorize: VectorizeConfig = field(default_factory=VectorizeConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)
    generate: SVGConfig = field(default_factory=SVGConfig)


# Quality presets
QUALITY_PRESETS: dict[str, dict] = {
    "fast": {
        "preprocess": {"denoise": False},
        "quantize": {"max_colors": 16},
        "vectorize": {"filter_speckle": 8},
        "optimize": {"simplify": 2.0},
    },
    "balanced": {
        "preprocess": {"denoise": True},
        "quantize": {"max_colors": 32},
        "vectorize": {"filter_speckle": 4},
        "optimize": {"simplify": 1.0},
    },
    "high": {
        "preprocess": {"denoise": True},
        "quantize": {"max_colors": 64},
        "vectorize": {"filter_speckle": 2},
        "optimize": {"simplify": 0.5},
    },
    "maximum": {
        "preprocess": {"denoise": True},
        "quantize": {"max_colors": 128},
        "vectorize": {"filter_speckle": 1},
        "optimize": {"simplify": 0.2},
    },
}
