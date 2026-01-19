"""Command-line interface for flat2svg."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .core.types import (
    PipelineConfig,
    PreprocessConfig,
    QuantizeConfig,
    ExtractConfig,
    VectorizeConfig,
    OptimizeConfig,
    SVGConfig,
    QUALITY_PRESETS,
)
from .pipeline import Pipeline

app = typer.Typer(
    name="flat2svg",
    help="Convert flat illustrations to clean SVG vector graphics.",
    add_completion=False,
)
console = Console()


def _apply_preset(config: PipelineConfig, preset_name: str) -> None:
    """Apply a quality preset to the configuration."""
    if preset_name not in QUALITY_PRESETS:
        return

    preset = QUALITY_PRESETS[preset_name]

    if "preprocess" in preset:
        for key, value in preset["preprocess"].items():
            setattr(config.preprocess, key, value)

    if "quantize" in preset:
        for key, value in preset["quantize"].items():
            setattr(config.quantize, key, value)

    if "vectorize" in preset:
        for key, value in preset["vectorize"].items():
            setattr(config.vectorize, key, value)

    if "optimize" in preset:
        for key, value in preset["optimize"].items():
            setattr(config.optimize, key, value)


@app.command()
def convert(
    input_path: Path = typer.Argument(
        ...,
        help="Input image file or directory",
        exists=True,
    ),
    output_path: Optional[Path] = typer.Option(
        None,
        "-o",
        "--output",
        help="Output SVG file or directory",
    ),
    # Color options
    colors: Optional[int] = typer.Option(
        None,
        "-c",
        "--colors",
        help="Number of colors (auto-detect if not specified)",
        min=2,
        max=128,
    ),
    # Quality preset
    quality: str = typer.Option(
        "balanced",
        "-q",
        "--quality",
        help="Quality preset: fast, balanced, high, maximum",
    ),
    # Quality fine-tuning
    simplify: float = typer.Option(
        1.0,
        "--simplify",
        help="Path simplification factor (0.1-10.0)",
        min=0.1,
        max=10.0,
    ),
    # Preprocessing options
    denoise: bool = typer.Option(
        True,
        "--denoise/--no-denoise",
        help="Apply edge-preserving denoising",
    ),
    upscale: bool = typer.Option(
        True,
        "--upscale/--no-upscale",
        help="Upscale small images for better results",
    ),
    background: Optional[str] = typer.Option(
        None,
        "--bg",
        help="Background color for transparent images (hex, e.g., #ffffff)",
    ),
    # Smoothness option
    smoothness: int = typer.Option(
        1,
        "-s",
        "--smoothness",
        help="Curve smoothness level 1-3 (1=default, 2=smooth, 3=very smooth)",
        min=1,
        max=3,
    ),
    # Advanced options
    min_area: int = typer.Option(
        10,
        "--min-area",
        help="Minimum region area in pixels",
        min=1,
    ),
    corner_threshold: float = typer.Option(
        120.0,
        "--corner-threshold",
        help="Corner detection angle in degrees (higher=smoother curves)",
        min=10.0,
        max=180.0,
    ),
    # Output options
    pretty: bool = typer.Option(
        False,
        "--pretty",
        help="Pretty-print SVG output",
    ),
    # Batch options
    recursive: bool = typer.Option(
        False,
        "-r",
        "--recursive",
        help="Process directories recursively",
    ),
    pattern: str = typer.Option(
        "*.png,*.jpg,*.jpeg,*.webp",
        "--pattern",
        help="File patterns to match (comma-separated)",
    ),
) -> None:
    """Convert raster images to clean SVG vector graphics."""
    # Map smoothness level to settings
    # Level 1: default, Level 2: smooth, Level 3: very smooth
    # Higher corner_threshold = smoother curves (fewer corners detected)
    # Higher splice_threshold = more segments merged into curves
    smoothness_settings = {
        1: {"corner_threshold": 120, "splice_threshold": 90, "path_precision": 5, "max_iterations": 20},
        2: {"corner_threshold": 150, "splice_threshold": 120, "path_precision": 6, "max_iterations": 25},
        3: {"corner_threshold": 175, "splice_threshold": 150, "path_precision": 8, "max_iterations": 30},
    }
    settings = smoothness_settings.get(smoothness, smoothness_settings[1])

    # Allow manual override of corner_threshold
    effective_corner_threshold = corner_threshold if corner_threshold != 120.0 else settings["corner_threshold"]

    # Build configuration
    config = PipelineConfig(
        preprocess=PreprocessConfig(
            denoise=denoise,
            upscale_threshold=256 if upscale else 0,
            background_color=(255, 255, 255) if background is None else None,
        ),
        quantize=QuantizeConfig(
            n_colors=colors,
        ),
        extract=ExtractConfig(
            min_area=min_area,
        ),
        vectorize=VectorizeConfig(
            corner_threshold=effective_corner_threshold,
            splice_threshold=settings["splice_threshold"],
            path_precision=settings["path_precision"],
            max_iterations=settings["max_iterations"],
        ),
        optimize=OptimizeConfig(
            simplify=simplify,
        ),
        generate=SVGConfig(
            pretty=pretty,
        ),
    )

    # Apply quality preset
    _apply_preset(config, quality)

    # Override with explicit colors if specified
    if colors is not None:
        config.quantize.n_colors = colors

    # Create pipeline
    pipeline = Pipeline(config)

    # Determine input files
    if input_path.is_file():
        files = [input_path]
    else:
        patterns = [p.strip() for p in pattern.split(",")]
        files = []
        for pat in patterns:
            if recursive:
                files.extend(input_path.rglob(pat))
            else:
                files.extend(input_path.glob(pat))
        files = sorted(set(files))

    if not files:
        console.print("[red]No matching files found.[/red]")
        raise typer.Exit(1)

    # Process files
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for file in files:
            task = progress.add_task(f"Converting {file.name}...", total=None)

            try:
                # Determine output path
                if output_path is None:
                    out = file.with_suffix(".svg")
                elif output_path.suffix == ".svg":
                    out = output_path
                else:
                    # output_path is a directory
                    output_path.mkdir(parents=True, exist_ok=True)
                    out = output_path / file.with_suffix(".svg").name

                result = pipeline.convert_file(file, out, background=background)

                progress.update(task, description=f"[green]Done:[/green] {file.name}")
                console.print(
                    f"  [dim]{len(result.palette)} colors, "
                    f"{result.path_count} paths[/dim]"
                )

            except Exception as e:
                progress.update(
                    task, description=f"[red]Failed:[/red] {file.name} - {e}"
                )

    console.print("\n[green]Conversion complete![/green]")


@app.command()
def info(
    input_path: Path = typer.Argument(
        ...,
        help="Image file to analyze",
        exists=True,
    ),
) -> None:
    """Analyze an image and show recommended settings."""
    from .utils.image import load_image
    from .pipeline.quantize import ColorQuantizer

    image = load_image(input_path)
    h, w = image.shape[:2]
    channels = image.shape[2] if len(image.shape) > 2 else 1

    console.print(f"\n[bold]Image Info:[/bold] {input_path.name}")
    console.print(f"  Size: {w} x {h} pixels")
    console.print(f"  Channels: {channels} ({'RGBA' if channels == 4 else 'RGB'})")

    # Estimate optimal colors
    quantizer = ColorQuantizer()
    import cv2

    if channels == 4:
        rgb = image[:, :, :3]
    else:
        rgb = image
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    optimal_colors = quantizer._auto_detect_colors(lab)

    console.print(f"\n[bold]Recommendations:[/bold]")
    console.print(f"  Optimal colors: {optimal_colors}")

    if min(w, h) < 256:
        console.print("  [yellow]Small image - upscaling recommended[/yellow]")

    console.print(f"\n[dim]Run: flat2svg convert {input_path} -c {optimal_colors}[/dim]")


if __name__ == "__main__":
    app()
