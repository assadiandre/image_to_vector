"""Image I/O utilities."""

from pathlib import Path
import numpy as np
from PIL import Image


def load_image(path: str | Path) -> np.ndarray:
    """
    Load an image file and return as numpy array (RGB or RGBA).

    Args:
        path: Path to the image file

    Returns:
        numpy array with shape (H, W, 3) for RGB or (H, W, 4) for RGBA
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = Image.open(path)

    # Convert to RGB or RGBA
    if img.mode == "RGBA":
        return np.array(img)
    elif img.mode == "LA" or img.mode == "PA":
        return np.array(img.convert("RGBA"))
    elif img.mode == "P":
        # Palette mode - check for transparency
        if img.info.get("transparency") is not None:
            return np.array(img.convert("RGBA"))
        return np.array(img.convert("RGB"))
    else:
        return np.array(img.convert("RGB"))


def save_svg(svg_content: str, path: str | Path) -> None:
    """
    Save SVG content to a file.

    Args:
        svg_content: SVG string to save
        path: Output file path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg_content, encoding="utf-8")
