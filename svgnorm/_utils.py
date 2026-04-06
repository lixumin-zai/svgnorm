import copy
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from PIL import ImageColor
from svgpathtools import parse_path, Line


# ===========================================================================
# Shape → Path conversion
# ===========================================================================

def shape_to_path(elem: ET.Element) -> None:
    """Convert primitive shapes (rect, circle, etc.) to <path> in-place."""
    tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

    if tag == 'rect':
        x = float(elem.attrib.get('x', 0))
        y = float(elem.attrib.get('y', 0))
        w = float(elem.attrib.get('width', 0))
        h = float(elem.attrib.get('height', 0))
        elem.attrib['d'] = f"M {x} {y} L {x+w} {y} L {x+w} {y+h} L {x} {y+h} Z"
    elif tag == 'circle':
        cx = float(elem.attrib.get('cx', 0))
        cy = float(elem.attrib.get('cy', 0))
        r  = float(elem.attrib.get('r',  0))
        elem.attrib['d'] = (f"M {cx-r} {cy} A {r} {r} 0 1 0 {cx+r} {cy} "
                            f"A {r} {r} 0 1 0 {cx-r} {cy} Z")
    elif tag == 'ellipse':
        cx = float(elem.attrib.get('cx', 0))
        cy = float(elem.attrib.get('cy', 0))
        rx = float(elem.attrib.get('rx', 0))
        ry = float(elem.attrib.get('ry', 0))
        elem.attrib['d'] = (f"M {cx-rx} {cy} A {rx} {ry} 0 1 0 {cx+rx} {cy} "
                            f"A {rx} {ry} 0 1 0 {cx-rx} {cy} Z")
    elif tag == 'line':
        x1 = float(elem.attrib.get('x1', 0))
        y1 = float(elem.attrib.get('y1', 0))
        x2 = float(elem.attrib.get('x2', 0))
        y2 = float(elem.attrib.get('y2', 0))
        elem.attrib['d'] = f"M {x1} {y1} L {x2} {y2}"
    elif tag in ('polyline', 'polygon'):
        pts = re.split(r'[, ]+', elem.attrib.get('points', '').strip())
        parts = [("M" if i == 0 else "L") + f" {pts[i]} {pts[i+1]}"
                 for i in range(0, len(pts) - 1, 2)]
        if tag == 'polygon':
            parts.append("Z")
        elem.attrib['d'] = " ".join(parts)

    for attr in ('x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry',
                 'x1', 'y1', 'x2', 'y2', 'points'):
        elem.attrib.pop(attr, None)
    elem.tag = 'path'


def flatten_path(path_d: str) -> str:
    """Flatten all curve segments (C, Q, A, H, V) to M/L/Z in original coords."""
    try:
        path = parse_path(path_d)
        if not path:
            return path_d
        new_d: list[str] = []
        for seg in path:
            if isinstance(seg, Line):
                if not new_d:
                    new_d.append(f"M {seg.start.real} {seg.start.imag}")
                new_d.append(f"L {seg.end.real} {seg.end.imag}")
            else:
                if not new_d:
                    new_d.append(f"M {seg.start.real} {seg.start.imag}")
                for i in range(1, 11):
                    pt = seg.point(i / 10)
                    new_d.append(f"L {pt.real} {pt.imag}")
        if path.isclosed():
            new_d.append("Z")
        return " ".join(new_d)
    except Exception:
        return path_d


def sample_path(path_d: str, num_points: int) -> str:
    """Sample a path at num_points evenly-spaced parameter values → M/L/Z."""
    try:
        path = parse_path(path_d)
        if not path:
            return path_d
        points = []
        for i in range(num_points):
            pt = path.point(i / (num_points - 1))
            points.append((pt.real, pt.imag))
        parts = [f"M {points[0][0]} {points[0][1]}"]
        for pt in points[1:]:
            parts.append(f"L {pt[0]} {pt[1]}")
        if path.isclosed():
            parts.append("Z")
        return " ".join(parts)
    except Exception:
        return path_d


def split_subpaths(d: str) -> list[str]:
    """Split a flattened d string into individual subpaths (one M per entry)."""
    parts = re.split(r'\s+(?=M[\s,])', d.strip())
    return [p.strip() for p in parts if p.strip()]


# ===========================================================================
# SVG transform parsing and application
# ===========================================================================

def parse_transform(transform_str: str) -> np.ndarray:
    """Parse SVG transform string → 3×3 affine matrix (right-to-left composition)."""
    matrix = np.eye(3)
    for m in re.finditer(r'(\w+)\(([^)]+)\)', transform_str):
        func = m.group(1)
        args = [float(v) for v in re.split(r'[,\s]+', m.group(2).strip()) if v]
        t = np.eye(3)
        if func == 'translate':
            tx, ty = args[0], (args[1] if len(args) > 1 else 0.0)
            t = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=float)
        elif func == 'scale':
            sx = args[0]; sy = args[1] if len(args) > 1 else sx
            t = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=float)
        elif func == 'rotate':
            a = np.radians(args[0])
            ca, sa = np.cos(a), np.sin(a)
            r = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=float)
            if len(args) == 3:
                cx, cy = args[1], args[2]
                t1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)
                t2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)
                t = t1 @ r @ t2
            else:
                t = r
        elif func == 'skewX':
            t = np.array([[1, np.tan(np.radians(args[0])), 0],
                          [0, 1, 0], [0, 0, 1]], dtype=float)
        elif func == 'skewY':
            t = np.array([[1, 0, 0],
                          [np.tan(np.radians(args[0])), 1, 0], [0, 0, 1]], dtype=float)
        elif func == 'matrix' and len(args) == 6:
            a, b, c, d, e, f = args
            t = np.array([[a, c, e], [b, d, f], [0, 0, 1]], dtype=float)
        matrix = matrix @ t
    return matrix


def transform_flat_path(d: str, matrix: np.ndarray) -> str:
    """Apply affine matrix to all M/L coordinate pairs in a flat M/L/Z path."""
    if np.allclose(matrix, np.eye(3)):
        return d
    parts = d.split()
    result: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok in ('M', 'L') and i + 2 < len(parts):
            pt = matrix @ np.array([float(parts[i + 1]), float(parts[i + 2]), 1.0])
            result += [tok, str(pt[0]), str(pt[1])]
            i += 3
        elif tok == 'Z':
            result.append('Z')
            i += 1
        else:
            result.append(tok)
            i += 1
    return ' '.join(result)


def clamp_flat_path(d: str, max_val: int) -> str:
    """Round and clamp all coordinates in a flat M/L/Z path to [0, max_val]."""
    parts = d.split()
    result: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok in ('M', 'L') and i + 2 < len(parts):
            x = max(0, min(max_val, round(float(parts[i + 1]))))
            y = max(0, min(max_val, round(float(parts[i + 2]))))
            result += [tok, str(x), str(y)]
            i += 3
        elif tok == 'Z':
            result.append('Z')
            i += 1
        else:
            result.append(tok)
            i += 1
    return ' '.join(result)


# ===========================================================================
# Path simplification (Douglas-Peucker)
# ===========================================================================

def douglas_peucker(points: list[tuple[float, float]],
                    epsilon: float) -> list[tuple[float, float]]:
    """Reduce a polyline to key turning points using the Douglas-Peucker algorithm."""
    if len(points) <= 2:
        return list(points)
    p0 = np.array(points[0], dtype=float)
    p1 = np.array(points[-1], dtype=float)
    line = p1 - p0
    line_len = float(np.linalg.norm(line))

    if line_len < 1e-9:
        dists = [float(np.linalg.norm(np.array(p, dtype=float) - p0))
                 for p in points[1:-1]]
    else:
        unit = line / line_len
        dists = [abs(float(np.cross(unit, np.array(p, dtype=float) - p0)))
                 for p in points[1:-1]]

    max_dist = max(dists)
    max_idx = dists.index(max_dist) + 1  # +1 because we skipped points[0]

    if max_dist > epsilon:
        left  = douglas_peucker(points[:max_idx + 1], epsilon)
        right = douglas_peucker(points[max_idx:], epsilon)
        return left[:-1] + right
    return [points[0], points[-1]]


def simplify_flat_path(d: str, epsilon: float = 1.5) -> str:
    """Apply Douglas-Peucker to reduce collinear/near-collinear points."""
    parts = d.split()
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    current: list[tuple[float, float]] = []
    closed = False
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok == 'M' and i + 2 < len(parts):
            if current:
                subpaths.append((current, closed))
            current = [(float(parts[i + 1]), float(parts[i + 2]))]
            closed = False
            i += 3
        elif tok == 'L' and i + 2 < len(parts):
            current.append((float(parts[i + 1]), float(parts[i + 2])))
            i += 3
        elif tok == 'Z':
            closed = True
            i += 1
        else:
            i += 1
    if current:
        subpaths.append((current, closed))

    out: list[str] = []
    for pts, is_closed in subpaths:
        simplified = douglas_peucker(pts, epsilon)
        if len(simplified) < 2:
            continue
        out.append(f"M {simplified[0][0]} {simplified[0][1]}")
        for pt in simplified[1:]:
            out.append(f"L {pt[0]} {pt[1]}")
        if is_closed:
            out.append("Z")
    return ' '.join(out)


# ===========================================================================
# Style utilities
# ===========================================================================

def parse_style_attr(style_str: str) -> dict[str, str]:
    """Parse 'fill:red; stroke:blue' → {'fill': 'red', 'stroke': 'blue'}."""
    result: dict[str, str] = {}
    for decl in style_str.split(';'):
        decl = decl.strip()
        if ':' in decl:
            prop, _, val = decl.partition(':')
            result[prop.strip().lower()] = val.strip()
    return result


def normalize_color(color_str: str) -> str:
    """Convert any CSS color value to lowercase #rrggbb hex.

    Handles: named colors (red), rgb(...), hsl(...), #RGB, #RRGGBB.
    Returns the original string unchanged if conversion fails or if the
    value is 'none' / 'currentColor' / a token.
    """
    if not color_str:
        return color_str
    cs = color_str.strip().lower()
    if cs in ('none', 'currentcolor', 'inherit', 'transparent'):
        return cs
    if cs.startswith('<'):          # already a token, leave it
        return color_str
    try:
        rgb = ImageColor.getrgb(color_str)
        r, g, b = rgb[0], rgb[1], rgb[2]
        return f"#{r:02x}{g:02x}{b:02x}"
    except (ValueError, TypeError, AttributeError):
        return color_str


def blend_with_white(color: str, opacity: float) -> str:
    """Blend a CSS color with a white background at the given opacity [0,1]."""
    color = normalize_color(color)
    if not color or not color.startswith('#') or len(color) != 7:
        return color
    try:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        opacity = max(0.0, min(1.0, opacity))
        r2 = round(r * opacity + 255 * (1 - opacity))
        g2 = round(g * opacity + 255 * (1 - opacity))
        b2 = round(b * opacity + 255 * (1 - opacity))
        return f"#{r2:02x}{g2:02x}{b2:02x}"
    except (ValueError, TypeError):
        return color


# ===========================================================================
# Stroke-width tokens  <sw_N>
# ===========================================================================

_SW_BUCKETS = (1, 2, 4, 8)


def sw_to_token(sw_value: float, scale: float = 1.0) -> str:
    """Scale stroke-width and snap to nearest discrete bucket → <sw_N>."""
    scaled = max(0.0, sw_value * scale)
    nearest = min(_SW_BUCKETS, key=lambda b: abs(b - scaled))
    return f"<sw_{nearest}>"


def token_to_sw(token_str: str) -> str:
    """<sw_N> → N (numeric string for SVG attribute)."""
    m = re.fullmatch(r'<sw_(\d+)>', token_str)
    return m.group(1) if m else token_str


def sw_attrs_to_tokens(svg_str: str) -> str:
    """Replace stroke-width="N" with stroke-width="<sw_N>" (quantised to nearest bucket)."""
    return re.sub(
        r'stroke-width="([\d.]+)"',
        lambda m: f'stroke-width="{sw_to_token(float(m.group(1)))}"',
        svg_str,
    )


def tokens_to_sw(svg_str: str) -> str:
    """Replace all <sw_N> tokens with their numeric value."""
    return re.sub(r'<sw_(\d+)>', lambda m: m.group(1), svg_str)


# ===========================================================================
# Color helpers
# ===========================================================================

def color_to_token(color_str: str) -> str:
    """Any CSS color → <col_N> (256³ quantised to 16³, N in 0-4095).

    'none' / 'currentColor' etc. are returned unchanged.
    """
    if not color_str:
        return color_str
    color_str = normalize_color(color_str)
    if not color_str.startswith('#') or len(color_str) != 7:
        return color_str
    try:
        r = int(color_str[1:3], 16) // 16
        g = int(color_str[3:5], 16) // 16
        b = int(color_str[5:7], 16) // 16
        return f"<col_{r * 256 + g * 16 + b}>"
    except ValueError:
        return color_str


def token_to_color(token_str: str) -> str:
    """<col_N>  →  #RRGGBB."""
    m = re.fullmatch(r'<col_(\d+)>', token_str)
    if not m:
        return token_str
    n = int(m.group(1))
    r = (n // 256) * 16
    g = ((n % 256) // 16) * 16
    b = (n % 16) * 16
    return f"#{r:02x}{g:02x}{b:02x}"


# ===========================================================================
# Token ↔ number substitution for full SVG strings
# ===========================================================================

def coords_to_tokens(svg_str: str, target_size: int = 511) -> str:
    """Replace coordinates with <loc_N> tokens.

    Only two places are tokenised:
    - numbers inside  path d="..."  attributes
    - x/y attributes on <text ...> opening tags

    All other numeric attributes (width, height, cx, cy, r, …) are left as-is.
    Coordinates are strictly clamped to [0, target_size].
    """
    def clamp_token(val_str: str) -> str:
        val = max(0, min(target_size, round(float(val_str))))
        return f"<loc_{val}>"

    # 1. path d attribute
    def replace_d_attr(match: re.Match) -> str:
        new_d = re.sub(r'(-?\d+(?:\.\d+)?)', lambda m: clamp_token(m.group(1)),
                       match.group(1))
        return f'd="{new_d}"'

    svg_str = re.sub(r'(?<!\w)d="([^"]+)"', replace_d_attr, svg_str)

    # 2. x and y on <text ...> opening tags only
    def replace_text_tag(match: re.Match) -> str:
        tag = match.group(0)
        tag = re.sub(
            r'\bx="(-?\d+(?:\.\d+)?)"',
            lambda m: f'x="{clamp_token(m.group(1))}"',
            tag,
        )
        tag = re.sub(
            r'\by="(-?\d+(?:\.\d+)?)"',
            lambda m: f'y="{clamp_token(m.group(1))}"',
            tag,
        )
        return tag

    svg_str = re.sub(r'<text\b[^>]*>', replace_text_tag, svg_str)

    return svg_str


def tokens_to_coords(svg_str: str) -> str:
    """Replace <loc_N> tokens with their numeric value N."""
    return re.sub(r'<loc_(\d+)>', lambda m: m.group(1), svg_str)


def colors_to_tokens(svg_str: str) -> str:
    """Replace fill/stroke color values in SVG text with <col_N> tokens.

    After _normalize_colors() all colors are already #rrggbb, so we only
    need to match hex values here.  'none' is intentionally left as-is.
    """
    for attr in ('fill', 'stroke'):
        svg_str = re.sub(
            fr'{attr}="(#[0-9a-fA-F]{{6}})"',
            lambda m, a=attr: f'{a}="{color_to_token(m.group(1))}"',
            svg_str,
        )
    return svg_str


def tokens_to_colors(svg_str: str) -> str:
    """Replace <col_N> tokens with their #RRGGBB representation."""
    return re.sub(r'<col_(\d+)>', lambda m: token_to_color(f"<col_{m.group(1)}>"), svg_str)


# ===========================================================================
# LaTeX rendering via katex / mathjax npm (server-side)
# ===========================================================================

_PROJECT_ROOT = Path(__file__).parent.parent
_KATEX_CSS_CDN = "https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css"

_MATHJAX_SCRIPT = """
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {SVG} = require('mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const doc = mathjax.document('', {
    InputJax: new TeX({packages: ['base', 'ams']}),
    OutputJax: new SVG({fontCache: 'none'}),
});
const expr = JSON.parse(process.argv[1]);
const node = doc.convert(expr, {display: false});
process.stdout.write(adaptor.innerHTML(node));
"""

_KATEX_SCRIPT = (
    "const katex = require('katex');"
    "process.stdout.write(katex.renderToString(JSON.parse(process.argv[1]),"
    " {throwOnError: false}));"
)


def _node_run(script: str, expr: str) -> str | None:
    node = shutil.which('node')
    if not node:
        return None
    try:
        result = subprocess.run(
            [node, '-e', script, json.dumps(expr)],
            capture_output=True, text=True, timeout=15,
            cwd=str(_PROJECT_ROOT),
        )
        return result.stdout if result.returncode == 0 else None
    except Exception:
        return None


def render_latex_in_svg(svg_str: str) -> str:
    """Replace <text class="latex">expr</text> with rendered math SVG.

    Priority: MathJax pure SVG → KaTeX HTML in <foreignObject> → unchanged.
    """
    pattern = r'<text(\s[^>]*\bclass="[^"]*\blatex\b[^"]*"[^>]*)>([^<]*)</text>'
    if not re.search(pattern, svg_str):
        return svg_str

    katex_used = False

    def _replace(match: re.Match) -> str:
        nonlocal katex_used
        attrs_str = match.group(1)
        expr = match.group(2).strip()
        if not expr:
            return match.group(0)

        x_m = re.search(r'\bx="([^"]*)"', attrs_str)
        y_m = re.search(r'\by="([^"]*)"', attrs_str)
        x = x_m.group(1) if x_m else '0'
        y = y_m.group(1) if y_m else '0'

        math_svg = _node_run(_MATHJAX_SCRIPT, expr)
        if math_svg is not None:
            math_svg = re.sub(r'^<svg', f'<svg x="{x}" y="{y}"', math_svg, count=1)
            return math_svg

        html = _node_run(_KATEX_SCRIPT, expr)
        if html is not None:
            katex_used = True
            return (
                f'<foreignObject x="{x}" y="{y}" width="200" height="40">'
                f'<div xmlns="http://www.w3.org/1999/xhtml">{html}</div>'
                f'</foreignObject>'
            )
        return match.group(0)

    svg_str = re.sub(pattern, _replace, svg_str)

    if katex_used:
        css_tag = (
            '<foreignObject x="0" y="0" width="0" height="0">'
            f'<div xmlns="http://www.w3.org/1999/xhtml">'
            f'<link rel="stylesheet" href="{_KATEX_CSS_CDN}"/>'
            f'</div></foreignObject>'
        )
        svg_str = svg_str.replace('</svg>', css_tag + '</svg>', 1)

    return svg_str
