"""Stage 5: Path optimization."""

import re

from ..core.types import OptimizeConfig, VectorPath


class PathOptimizer:
    """Simplify and optimize vector paths."""

    def __init__(self, config: OptimizeConfig | None = None):
        self.config = config or OptimizeConfig()

    def optimize(self, paths: list[VectorPath]) -> list[VectorPath]:
        """
        Optimize all vector paths.

        Args:
            paths: List of VectorPath objects

        Returns:
            Optimized list of VectorPath objects
        """
        optimized = []

        for path in paths:
            opt_path = self._optimize_path(path)
            if opt_path.path_data:
                optimized.append(opt_path)

        return optimized

    def _optimize_path(self, path: VectorPath) -> VectorPath:
        """Optimize a single path."""
        optimized_data = []

        for d in path.path_data:
            # Round coordinates to reduce file size
            rounded = self._round_coordinates(d, self.config.decimal_places)

            # Simplify path if factor > 1
            if self.config.simplify > 1.0:
                rounded = self._simplify_path(rounded, self.config.simplify)

            if rounded.strip():
                optimized_data.append(rounded)

        return VectorPath(
            path_data=optimized_data,
            color=path.color,
            area=path.area,
            z_order=path.z_order,
        )

    def _round_coordinates(self, path_d: str, decimals: int) -> str:
        """Round coordinates in path data to reduce file size."""

        def round_number(match: re.Match) -> str:
            num = float(match.group())
            if num == int(num):
                return str(int(num))
            rounded = round(num, decimals)
            if rounded == int(rounded):
                return str(int(rounded))
            # Format and strip trailing zeros
            formatted = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")
            return formatted

        # Match floating point numbers (including negative)
        return re.sub(r"-?\d+\.?\d*", round_number, path_d)

    def _simplify_path(self, path_d: str, factor: float) -> str:
        """
        Simplify path by reducing coordinate precision.

        Higher factor = more simplification = smaller file but less detail.
        """
        # For simplification, we reduce precision further
        precision = max(0, int(self.config.decimal_places - factor))

        def reduce_precision(match: re.Match) -> str:
            num = float(match.group())
            if precision == 0:
                return str(int(round(num)))
            rounded = round(num, precision)
            if rounded == int(rounded):
                return str(int(rounded))
            return f"{rounded:.{precision}f}".rstrip("0").rstrip(".")

        return re.sub(r"-?\d+\.?\d*", reduce_precision, path_d)
