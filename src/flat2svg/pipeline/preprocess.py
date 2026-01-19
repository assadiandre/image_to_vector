"""Stage 1: Image preprocessing."""

import cv2
import numpy as np

from ..core.types import PreprocessConfig


class Preprocessor:
    """Prepare images for optimal vectorization."""

    def __init__(self, config: PreprocessConfig | None = None):
        self.config = config or PreprocessConfig()

    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Apply all preprocessing steps.

        Args:
            image: Input image as numpy array (RGB or RGBA)

        Returns:
            Preprocessed RGB image
        """
        result = image.copy()

        # Handle alpha channel
        if result.shape[2] == 4:
            result = self._handle_alpha(result)

        # Upscale small images (do this BEFORE other processing for better results)
        if self.config.upscale_threshold:
            result = self._upscale_if_needed(result)

        # Denoise
        if self.config.denoise:
            result = self._denoise(result)

        # Edge smoothing - creates anti-aliased edges for smoother vectorization
        if self.config.edge_smoothing:
            result = self._smooth_edges(result)

        # Morphological cleanup
        if self.config.morphological_cleanup:
            result = self._morphological_cleanup(result)

        return result

    def _handle_alpha(self, image: np.ndarray) -> np.ndarray:
        """Composite RGBA image on background."""
        alpha = image[:, :, 3:4] / 255.0
        rgb = image[:, :, :3]

        if self.config.background_color is not None:
            bg = np.full_like(rgb, self.config.background_color)
            composited = (rgb * alpha + bg * (1 - alpha)).astype(np.uint8)
        else:
            # No background - keep opaque pixels only
            composited = rgb.copy()
            composited[alpha[:, :, 0] < 0.5] = 255

        return composited

    def _upscale_if_needed(self, image: np.ndarray) -> np.ndarray:
        """Upscale images smaller than threshold using Lanczos."""
        h, w = image.shape[:2]
        if min(h, w) < self.config.upscale_threshold:
            factor = self.config.upscale_factor
            new_size = (int(w * factor), int(h * factor))
            return cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)
        return image

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Apply edge-preserving bilateral filter."""
        return cv2.bilateralFilter(
            image,
            d=9,
            sigmaColor=self.config.denoise_strength,
            sigmaSpace=self.config.denoise_strength,
        )

    def _morphological_cleanup(self, image: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up edges."""
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.kernel_size, self.config.kernel_size)
        )
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)

    def _smooth_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Apply edge-aware smoothing to create anti-aliased edges.
        
        This helps VTracer produce smoother curves by providing
        sub-pixel edge information through slight blurring.
        """
        radius = self.config.edge_smooth_radius
        if radius <= 0:
            return image
        
        # Use a small Gaussian blur to soften hard edges
        # The kernel size must be odd, so we use 2*radius + 1
        kernel_size = 2 * radius + 1
        
        # Apply bilateral filter - smooths while preserving strong edges
        # This creates subtle anti-aliasing without losing detail
        smoothed = cv2.bilateralFilter(
            image,
            d=kernel_size,
            sigmaColor=30,  # Moderate color smoothing
            sigmaSpace=radius * 2,
        )
        
        return smoothed
