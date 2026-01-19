"""Pipeline orchestrator - coordinates image-to-SVG conversion using VTracer."""

import re
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
import vtracer
from PIL import Image

from ..core.types import PipelineConfig, PipelineResult, VectorizeConfig
from ..utils.image import load_image, save_svg


class Pipeline:
    """Orchestrates image-to-SVG conversion using VTracer's native color mode."""

    def __init__(self, config: PipelineConfig | None = None):
        """
        Initialize the pipeline with configuration.

        Args:
            config: Pipeline configuration. Uses defaults if not provided.
        """
        self.config = config or PipelineConfig()

    def _detect_background_color(self, image: np.ndarray) -> tuple[int, int, int]:
        """Detect background color from image corners."""
        h, w = image.shape[:2]

        # Sample corners (10x10 pixel regions)
        corner_size = min(10, h // 10, w // 10)
        corners = [
            image[0:corner_size, 0:corner_size],                    # top-left
            image[0:corner_size, w-corner_size:w],                  # top-right
            image[h-corner_size:h, 0:corner_size],                  # bottom-left
            image[h-corner_size:h, w-corner_size:w],                # bottom-right
        ]

        # Get average color from all corners
        all_pixels = np.concatenate([c.reshape(-1, 3) for c in corners])
        avg_color = np.mean(all_pixels, axis=0).astype(int)

        return tuple(avg_color)

    def convert(
        self,
        image: np.ndarray,
        background: str | None = None,
    ) -> PipelineResult:
        """
        Convert an image array to SVG using VTracer directly.

        Args:
            image: Input image as numpy array (RGB or RGBA)
            background: Optional background color for SVG

        Returns:
            PipelineResult containing SVG string and metadata
        """
        original_height, original_width = image.shape[:2]

        # Handle RGBA by compositing on white background
        if image.shape[2] == 4:
            alpha = image[:, :, 3:4] / 255.0
            rgb = image[:, :, :3]
            bg_color = (255, 255, 255)
            if background:
                # Parse hex color
                bg = background.lstrip('#')
                bg_color = tuple(int(bg[i:i+2], 16) for i in (0, 2, 4))
            bg_array = np.full_like(rgb, bg_color)
            image = (rgb * alpha + bg_array * (1 - alpha)).astype(np.uint8)

        # Detect background color from corners
        detected_bg = self._detect_background_color(image)

        # Convert to PNG bytes for VTracer
        pil_image = Image.fromarray(image)
        buffer = BytesIO()
        pil_image.save(buffer, format='PNG')
        img_bytes = buffer.getvalue()

        # Get vectorization config
        vc = self.config.vectorize

        # Use VTracer's native color mode
        svg = vtracer.convert_raw_image_to_svg(
            img_bytes,
            img_format='png',
            colormode='color',
            hierarchical='cutout',
            mode=vc.mode,
            filter_speckle=vc.filter_speckle,
            color_precision=6,
            layer_difference=16,
            corner_threshold=int(vc.corner_threshold),
            length_threshold=vc.length_threshold,
            max_iterations=vc.max_iterations,
            splice_threshold=int(vc.splice_threshold),
            path_precision=vc.path_precision,
        )

        # Add solid background rectangle to fix cutout gaps
        bg_hex = '#{:02X}{:02X}{:02X}'.format(*detected_bg)
        bg_rect = f'<rect width="{original_width}" height="{original_height}" fill="{bg_hex}"/>\n'

        # Insert background rect after opening svg tag
        svg = re.sub(r'(<svg[^>]*>)\n?', r'\1\n' + bg_rect, svg)

        # Extract colors from SVG for metadata
        colors = self._extract_colors(svg)

        # Count paths
        path_count = svg.count('<path')

        return PipelineResult(
            svg=svg,
            palette=colors,
            path_count=path_count,
            original_size=(original_width, original_height),
        )

    def _extract_colors(self, svg: str) -> list[tuple[int, int, int]]:
        """Extract unique colors from SVG fill attributes."""
        pattern = r'fill="#([0-9A-Fa-f]{6})"'
        matches = re.findall(pattern, svg)
        colors = []
        seen = set()
        for hex_color in matches:
            if hex_color not in seen:
                seen.add(hex_color)
                r = int(hex_color[0:2], 16)
                g = int(hex_color[2:4], 16)
                b = int(hex_color[4:6], 16)
                colors.append((r, g, b))
        return colors

    def convert_file(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        background: str | None = None,
    ) -> PipelineResult:
        """
        Convert an image file to SVG.

        Args:
            input_path: Path to input image
            output_path: Path for output SVG (auto-generated if None)
            background: Optional background color

        Returns:
            PipelineResult containing SVG string and metadata
        """
        input_path = Path(input_path)

        if output_path is None:
            output_path = input_path.with_suffix(".svg")
        else:
            output_path = Path(output_path)

        # Load image
        image = load_image(input_path)

        # Convert
        result = self.convert(image, background=background)

        # Save
        save_svg(result.svg, output_path)

        return result
