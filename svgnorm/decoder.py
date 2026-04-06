from .config import SVGConfig
from ._utils import tokens_to_coords, tokens_to_colors, tokens_to_sw, render_latex_in_svg


class SVGDecoder:
    """Decode training text (token-encoded SVG) back to renderable SVG.

    The decoder is the inverse of the tokenisation steps only — path geometry
    (M/L/Z flattening) is lossy and is NOT reversed.

    Pipeline
    --------
    1. <loc_N>  → N          (coordinate tokens)
    2. <col_N>  → #RRGGBB    (colour tokens)
    3. <sw_N>   → N          (stroke-width tokens)
    4. <text class="latex">  → KaTeX/MathJax SVG  (requires node + npm pkg)
    """

    def __init__(self, config: SVGConfig | None = None):
        self.config = config or SVGConfig()

    def decode(self, token_svg: str) -> str:
        svg = tokens_to_coords(token_svg)
        svg = tokens_to_colors(svg)
        svg = tokens_to_sw(svg)
        svg = render_latex_in_svg(svg)
        return svg
