"""Stage 3: Per-color mask extraction."""

import cv2
import numpy as np

from ..core.types import ColorMask, ExtractConfig


class MaskExtractor:
    """Create binary masks for each color region."""

    def __init__(self, config: ExtractConfig | None = None):
        self.config = config or ExtractConfig()

    def extract(
        self,
        quantized: np.ndarray,
        palette: list[tuple[int, int, int]],
    ) -> list[ColorMask]:
        """
        Extract binary masks for each color in the palette.

        Args:
            quantized: Quantized RGB image
            palette: List of RGB color tuples

        Returns:
            List of ColorMask objects, sorted by area (largest first)
        """
        masks = []

        for color in palette:
            mask = self._create_mask(quantized, color)
            area = np.sum(mask > 0)

            # Skip small regions
            if area < self.config.min_area:
                continue

            # Apply morphological cleanup if enabled
            if self.config.morphological_cleanup:
                mask = self._cleanup_mask(mask)
                area = np.sum(mask > 0)
                if area < self.config.min_area:
                    continue

            masks.append(
                ColorMask(
                    color=color,
                    mask=mask,
                    area=area,
                    z_order=0,
                )
            )

        # Sort by area (largest = background = lowest z_order)
        masks.sort(key=lambda m: m.area, reverse=True)

        # Assign z_order based on area (largest in back)
        for i, mask in enumerate(masks):
            mask.z_order = i

        return masks

    def _create_mask(
        self, image: np.ndarray, color: tuple[int, int, int]
    ) -> np.ndarray:
        """Create a binary mask for a specific color."""
        # Create mask where all channels match
        color_array = np.array(color, dtype=np.uint8)
        matches = np.all(image == color_array, axis=2)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[matches] = 255
        return mask

    def _cleanup_mask(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean mask edges."""
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.kernel_size, self.config.kernel_size)
        )

        # Close small holes
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Remove small noise
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        return cleaned
