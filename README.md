# flat2svg

Convert flat illustrations to clean SVG vector graphics.

## Installation

```bash
pip install -e .
```

## Usage

```bash
# Basic conversion
flat2svg convert image.png -o image.svg

# With options
flat2svg convert image.png -c 8 -q high -o output.svg

# Batch processing
flat2svg convert ./images/ -o ./svgs/ -r
```

## Options

- `-c, --colors`: Number of colors (auto-detect if omitted)
- `-q, --quality`: Preset (fast, balanced, high, maximum)
- `--simplify`: Path simplification factor
- `--denoise/--no-denoise`: Edge-preserving denoising
- `-r, --recursive`: Batch process directories
