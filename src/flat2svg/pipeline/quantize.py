"""Stage 2: Color quantization."""

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ..core.types import QuantizeConfig


class ColorQuantizer:
    """Reduce image to optimal color palette using K-means in CIELAB."""

    def __init__(self, config: QuantizeConfig | None = None):
        self.config = config or QuantizeConfig()

    def quantize(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        """
        Quantize image colors.

        Args:
            image: RGB image as numpy array

        Returns:
            - Quantized image with each pixel set to nearest palette color
            - List of palette colors as RGB tuples
        """
        # Convert to working color space
        if self.config.color_space == "lab":
            working = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        else:
            working = image.copy()

        # Determine number of colors
        n_colors = self.config.n_colors
        if n_colors is None:
            n_colors = self._auto_detect_colors(working)

        # Clamp to valid range
        n_colors = max(self.config.min_colors, min(n_colors, self.config.max_colors))

        # Perform K-means quantization
        quantized, palette_lab = self._kmeans_quantize(working, n_colors)

        # Convert back to RGB
        if self.config.color_space == "lab":
            quantized = cv2.cvtColor(quantized, cv2.COLOR_LAB2RGB)
            palette = self._lab_palette_to_rgb(palette_lab)
        else:
            palette = [tuple(c) for c in palette_lab]

        return quantized, palette

    def _auto_detect_colors(self, image: np.ndarray) -> int:
        """Use elbow method to find optimal number of colors."""
        pixels = image.reshape(-1, 3).astype(np.float32)

        # Sample pixels for speed
        max_samples = 10000
        if len(pixels) > max_samples:
            indices = np.random.default_rng(self.config.random_state).choice(
                len(pixels), max_samples, replace=False
            )
            pixels = pixels[indices]

        inertias = []
        k_range = list(range(self.config.min_colors, min(self.config.max_colors + 1, 17)))

        for k in k_range:
            kmeans = MiniBatchKMeans(
                n_clusters=k, random_state=self.config.random_state, n_init=3
            )
            kmeans.fit(pixels)
            inertias.append(kmeans.inertia_)

        # Find elbow point
        optimal_k = self._find_elbow(k_range, inertias)
        return optimal_k

    def _find_elbow(self, k_values: list[int], inertias: list[float]) -> int:
        """Find elbow point in inertia curve using second derivative."""
        if len(inertias) < 3:
            return k_values[0]

        # Normalize inertias
        inertias = np.array(inertias)
        inertias = inertias / inertias[0]

        # Compute second derivative
        diffs = np.diff(inertias)
        diffs2 = np.diff(diffs)

        # Find maximum second derivative (elbow)
        elbow_idx = np.argmax(diffs2) + 1

        return k_values[min(elbow_idx, len(k_values) - 1)]

    def _kmeans_quantize(
        self, image: np.ndarray, n_colors: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform K-means quantization."""
        h, w = image.shape[:2]
        pixels = image.reshape(-1, 3).astype(np.float32)

        kmeans = MiniBatchKMeans(
            n_clusters=n_colors,
            random_state=self.config.random_state,
            batch_size=1024,
            n_init=10,
        )
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_

        # Reconstruct quantized image
        quantized = centers[labels].reshape(h, w, 3).astype(np.uint8)
        palette = centers.astype(np.uint8)

        return quantized, palette

    def _lab_palette_to_rgb(
        self, lab_palette: np.ndarray
    ) -> list[tuple[int, int, int]]:
        """Convert LAB palette to RGB tuples."""
        palette_img = lab_palette.reshape(1, -1, 3).astype(np.uint8)
        rgb_img = cv2.cvtColor(palette_img, cv2.COLOR_LAB2RGB)
        return [tuple(int(c) for c in color) for color in rgb_img[0]]
