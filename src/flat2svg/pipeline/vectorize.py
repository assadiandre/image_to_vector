"""Stage 4: Vectorization using VTracer."""

import re
from io import BytesIO

import numpy as np
import vtracer
from PIL import Image

from ..core.types import ColorMask, VectorPath, VectorizeConfig


class Vectorizer:
    """Convert binary masks to vector paths using VTracer."""

    def __init__(self, config: VectorizeConfig | None = None):
        self.config = config or VectorizeConfig()

    def vectorize_all(self, masks: list[ColorMask]) -> list[VectorPath]:
        """
        Vectorize all color masks.

        Args:
            masks: List of ColorMask objects

        Returns:
            List of VectorPath objects
        """
        paths = []
        for mask in masks:
            path = self.vectorize_mask(mask)
            if path and path.path_data:
                paths.append(path)
        return paths

    def vectorize_mask(self, mask: ColorMask) -> VectorPath:
        """
        Vectorize a single color mask using VTracer.

        Args:
            mask: ColorMask object with binary mask

        Returns:
            VectorPath with SVG path data
        """
        # Convert mask to RGB image (VTracer expects RGB)
        rgb_mask = np.zeros((*mask.mask.shape, 3), dtype=np.uint8)
        rgb_mask[mask.mask > 127] = [255, 255, 255]

        # Convert to PNG bytes
        img = Image.fromarray(rgb_mask)
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()

        # Use VTracer to convert
        svg_str = vtracer.convert_raw_image_to_svg(
            img_bytes,
            img_format="png",
            colormode="binary",
            hierarchical="stacked",
            mode=self.config.mode,
            filter_speckle=self.config.filter_speckle,
            corner_threshold=int(self.config.corner_threshold),
            length_threshold=self.config.length_threshold,
            splice_threshold=int(self.config.splice_threshold),
            path_precision=self.config.path_precision,
            max_iterations=self.config.max_iterations,
        )

        # Extract path data from SVG
        path_data = self._extract_path_data(svg_str)

        return VectorPath(
            path_data=path_data,
            color=mask.color,
            area=mask.area,
            z_order=mask.z_order,
        )

    def _extract_path_data(self, svg_str: str) -> list[str]:
        """Extract path 'd' attributes from SVG string."""
        # Match path d attributes (excluding the background black fill)
        pattern = r'<path[^>]*fill="(?!#000000)[^"]*"[^>]*d="([^"]+)"'
        matches = re.findall(pattern, svg_str)

        if not matches:
            # Try alternate pattern where d comes before fill
            pattern = r'd="([^"]+)"[^>]*fill="(?!#000000)[^"]*"'
            matches = re.findall(pattern, svg_str)

        if not matches:
            # Fallback: get any white filled paths
            pattern = r'fill="#ffffff"[^>]*d="([^"]+)"'
            matches = re.findall(pattern, svg_str, re.IGNORECASE)

        if not matches:
            # Last resort: get all path d attributes
            pattern = r'd="([^"]+)"'
            matches = re.findall(pattern, svg_str)

        return matches
