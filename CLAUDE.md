# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
pip install -e .          # install in editable mode (required before running anything)
pip install -e ".[dev]"   # include pytest
```

## Commands

```bash
# Run tests
python -m pytest tests/ -v

# Run a single test file
python -m pytest tests/test_roundtrip.py::test_color_token_roundtrip -v

# Run the example script
python main.py
```

## Architecture

This is the `svgnorm` Python package — a two-way codec between standard SVG and a normalised token format for training vision-language models.

### Package layout

```
svgnorm/
├── __init__.py     # Public API: SVGEncoder, SVGDecoder, SVGConfig
├── config.py       # SVGConfig(target_size=512, sample_points=100)
├── encoder.py      # SVGEncoder.encode(svg: str) → token_svg: str
├── decoder.py      # SVGDecoder.decode(token_svg: str) → svg: str
└── _utils.py       # Internal helpers (path, color, token conversion)
```

### Encoder pipeline (`encoder.py`)

1. Parse XML; compute aspect-preserving scale + centering offsets from `viewBox`/`width`/`height`
2. Fix canvas → `target_size × target_size` (default 512)
3. Convert primitive shapes (`rect`, `circle`, `ellipse`, `line`, `polyline`, `polygon`) → `<path>`
4. `class="curve"` paths → sampled at `sample_points` points (M/L/Z only)
5. All other paths → flatten bezier/arc (C/Q/A/H/V) → M/L/Z via `svgpathtools`
6. `<text>` position and `font-size` scaled proportionally; `class="latex"` text content preserved
7. Tokenise colours: `#RRGGBB` → `<col_N>` in `fill`/`stroke` attrs (256³ quantised to 16³)
8. Tokenise coordinates: numbers → `<loc_N>` in `d` and geometry attrs

Elements inside `<marker>` tags are excluded from coordinate transforms (steps 3–6).

### Decoder pipeline (`decoder.py`)

Reverses tokenisation only (path geometry loss is intentional):
1. `<loc_N>` → `N`
2. `<col_N>` → `#RRGGBB`

### Token mappings (`_utils.py`)

- **Color**: `col_idx = r*256 + g*16 + b` where r,g,b ∈ 0-15 (each channel divided by 16)
- **Coord**: clamped to `[0, target_size]` and rounded to int
- Key functions: `color_to_token`, `token_to_color`, `coords_to_tokens`, `tokens_to_coords`, `colors_to_tokens`, `tokens_to_colors`
