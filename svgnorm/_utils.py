import re
import xml.etree.ElementTree as ET
from svgpathtools import parse_path, Line


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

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
        r = float(elem.attrib.get('r', 0))
        elem.attrib['d'] = (
            f"M {cx-r} {cy} A {r} {r} 0 1 0 {cx+r} {cy} "
            f"A {r} {r} 0 1 0 {cx-r} {cy} Z"
        )

    elif tag == 'ellipse':
        cx = float(elem.attrib.get('cx', 0))
        cy = float(elem.attrib.get('cy', 0))
        rx = float(elem.attrib.get('rx', 0))
        ry = float(elem.attrib.get('ry', 0))
        elem.attrib['d'] = (
            f"M {cx-rx} {cy} A {rx} {ry} 0 1 0 {cx+rx} {cy} "
            f"A {rx} {ry} 0 1 0 {cx-rx} {cy} Z"
        )

    elif tag == 'line':
        x1 = float(elem.attrib.get('x1', 0))
        y1 = float(elem.attrib.get('y1', 0))
        x2 = float(elem.attrib.get('x2', 0))
        y2 = float(elem.attrib.get('y2', 0))
        elem.attrib['d'] = f"M {x1} {y1} L {x2} {y2}"

    elif tag in ('polyline', 'polygon'):
        points_str = elem.attrib.get('points', '').strip()
        if points_str:
            pts = re.split(r'[, ]+', points_str)
            parts = []
            for i in range(0, len(pts) - 1, 2):
                cmd = "M" if i == 0 else "L"
                parts.append(f"{cmd} {pts[i]} {pts[i+1]}")
            if tag == 'polygon':
                parts.append("Z")
            elem.attrib['d'] = " ".join(parts)

    for attr in ('x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry',
                 'x1', 'y1', 'x2', 'y2', 'points'):
        elem.attrib.pop(attr, None)

    elem.tag = 'path'


def flatten_path(path_d: str, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> str:
    """Flatten all curve segments (C, Q, A, H, V) to M/L/Z lines.

    svgpathtools parses every command (including H/V/C/Q/A) into typed segment
    objects, so iterating segments and using .point() covers all cases.
    """
    try:
        path = parse_path(path_d)
        if not path:
            return path_d

        new_d = []
        for seg in path:
            if isinstance(seg, Line):
                if not new_d:
                    sx = round(seg.start.real * scale + tx)
                    sy = round(seg.start.imag * scale + ty)
                    new_d.append(f"M {sx} {sy}")
                ex = round(seg.end.real * scale + tx)
                ey = round(seg.end.imag * scale + ty)
                new_d.append(f"L {ex} {ey}")
            else:
                # Bezier / Arc: sample 10 intermediate points
                num_samples = 10
                if not new_d:
                    sx = round(seg.start.real * scale + tx)
                    sy = round(seg.start.imag * scale + ty)
                    new_d.append(f"M {sx} {sy}")
                for i in range(1, num_samples + 1):
                    pt = seg.point(i / num_samples)
                    x = round(pt.real * scale + tx)
                    y = round(pt.imag * scale + ty)
                    new_d.append(f"L {x} {y}")

        if path.isclosed():
            new_d.append("Z")

        return " ".join(new_d)
    except Exception:
        return path_d


def sample_path(path_d: str, num_points: int, scale: float = 1.0,
                tx: float = 0.0, ty: float = 0.0) -> str:
    """Sample a path at *num_points* evenly-spaced parameter values → M/L/Z."""
    try:
        path = parse_path(path_d)
        if not path:
            return path_d

        points = []
        for i in range(num_points):
            t = i / (num_points - 1)
            pt = path.point(t)
            points.append((round(pt.real * scale + tx), round(pt.imag * scale + ty)))

        parts = [f"M {points[0][0]} {points[0][1]}"]
        for pt in points[1:]:
            parts.append(f"L {pt[0]} {pt[1]}")
        if path.isclosed():
            parts.append("Z")

        return " ".join(parts)
    except Exception:
        return path_d


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def color_to_token(color_str: str) -> str:
    """#RRGGBB  →  <col_N>  (256³ quantised to 16³, N in 0-4095)."""
    if not color_str or not color_str.startswith('#'):
        return color_str

    # Expand shorthand #RGB → #RRGGBB
    if len(color_str) == 4:
        color_str = '#' + ''.join(c * 2 for c in color_str[1:])

    if len(color_str) == 7:
        try:
            r = int(color_str[1:3], 16) // 16
            g = int(color_str[3:5], 16) // 16
            b = int(color_str[5:7], 16) // 16
            return f"<col_{r * 256 + g * 16 + b}>"
        except ValueError:
            pass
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


# ---------------------------------------------------------------------------
# Token ↔ number substitution for full SVG strings
# ---------------------------------------------------------------------------

def coords_to_tokens(svg_str: str, target_size: int = 512) -> str:
    """Replace numeric values in path *d* and geometric attributes with <loc_N>."""

    def clamp_token(val_str: str) -> str:
        val = max(0, min(target_size, round(float(val_str))))
        return f"<loc_{val}>"

    def replace_d_attr(match: re.Match) -> str:
        new_d = re.sub(r'(-?\d+(?:\.\d+)?)', lambda m: clamp_token(m.group(1)), match.group(1))
        return f'd="{new_d}"'

    svg_str = re.sub(r'd="([^"]+)"', replace_d_attr, svg_str)

    for attr in ('x', 'y', 'width', 'height', 'cx', 'cy', 'r', 'rx', 'ry',
                 'x1', 'y1', 'x2', 'y2'):
        svg_str = re.sub(
            fr'{attr}="(-?\d+(?:\.\d+)?)"',
            lambda m, a=attr: f'{a}="<loc_{max(0, min(target_size, round(float(m.group(1)))))}>"',
            svg_str,
        )

    return svg_str


def tokens_to_coords(svg_str: str) -> str:
    """Replace <loc_N> tokens with their numeric value N."""
    return re.sub(r'<loc_(\d+)>', lambda m: m.group(1), svg_str)


def colors_to_tokens(svg_str: str) -> str:
    """Replace #RRGGBB / #RGB values in fill/stroke attributes with <col_N>."""
    for attr in ('fill', 'stroke'):
        svg_str = re.sub(
            fr'{attr}="(#[0-9a-fA-F]{{3,6}})"',
            lambda m, a=attr: f'{a}="{color_to_token(m.group(1))}"',
            svg_str,
        )
    return svg_str


def tokens_to_colors(svg_str: str) -> str:
    """Replace <col_N> tokens with their #RRGGBB representation."""
    return re.sub(r'<col_(\d+)>', lambda m: token_to_color(f"<col_{m.group(1)}>"), svg_str)
