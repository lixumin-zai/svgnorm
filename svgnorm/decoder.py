from .config import SVGConfig
from ._utils import tokens_to_coords, tokens_to_colors


class SVGDecoder:
    """Decode training text (token-encoded SVG) back to renderable SVG.

    The decoder is the inverse of the tokenisation steps only — path geometry
    (M/L/Z flattening) is lossy and is NOT reversed.

    Pipeline
    --------
    1. Replace <loc_N> tokens with their numeric value N.
    2. Replace <col_N> tokens with their #RRGGBB colour string.
    """

    def __init__(self, config: SVGConfig | None = None):
        self.config = config or SVGConfig()

    def decode(self, token_svg: str) -> str:
        svg = tokens_to_coords(token_svg)
        svg = tokens_to_colors(svg)
        return svg
