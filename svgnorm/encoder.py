import re
import xml.etree.ElementTree as ET

from .config import SVGConfig
from ._utils import (
    shape_to_path,
    flatten_path,
    sample_path,
    coords_to_tokens,
    colors_to_tokens,
)


class SVGEncoder:
    """Encode standard SVG into normalised training text.

    Pipeline
    --------
    1. Parse XML; compute scale + centering offsets from viewBox/width/height.
    2. Fix canvas to target_size × target_size.
    3. Convert primitive shapes to <path>.
    4. class="curve" paths → sampled M/L/Z (sample_points points).
       All other paths → flattened M/L/Z (bezier/H/V/C/Q/A removed).
    5. Scale <text> positions and font-size proportionally.
       (Preserves class="latex" text content unchanged.)
    6. Tokenise colours:  #RRGGBB → <col_N>  in fill/stroke attributes.
    7. Tokenise coordinates: numbers → <loc_N>  in path d and geometry attrs.
    """

    def __init__(self, config: SVGConfig | None = None):
        self.config = config or SVGConfig()

    def encode(self, svg_code: str) -> str:
        try:
            ET.register_namespace('', "http://www.w3.org/2000/svg")
            root = ET.fromstring(svg_code)

            # ----------------------------------------------------------------
            # 1. Compute scale + offsets
            # ----------------------------------------------------------------
            ts = self.config.target_size
            orig_w, orig_h = float(ts), float(ts)
            min_x, min_y = 0.0, 0.0

            viewbox = root.attrib.get('viewBox')
            if viewbox:
                try:
                    parts = list(map(float, viewbox.replace(',', ' ').split()))
                    if len(parts) == 4:
                        min_x, min_y, orig_w, orig_h = parts
                except ValueError:
                    pass
            else:
                w_str = root.attrib.get('width', str(ts))
                h_str = root.attrib.get('height', str(ts))
                wm = re.search(r'([\d.]+)', w_str)
                hm = re.search(r'([\d.]+)', h_str)
                if wm and hm:
                    orig_w, orig_h = float(wm.group(1)), float(hm.group(1))

            if orig_w > 0 and orig_h > 0:
                scale = min(ts / orig_w, ts / orig_h)
                tx = (ts - orig_w * scale) / 2 - min_x * scale
                ty = (ts - orig_h * scale) / 2 - min_y * scale
            else:
                scale, tx, ty = 1.0, 0.0, 0.0

            # ----------------------------------------------------------------
            # 2. Fix viewBox / canvas
            # ----------------------------------------------------------------
            root.attrib['viewBox'] = f"0 0 {ts} {ts}"
            root.attrib['width'] = str(ts)
            root.attrib['height'] = str(ts)

            # Collect elements inside <marker> to exclude from transforms
            marker_elements: set[ET.Element] = set()
            for marker in root.iter():
                mtag = marker.tag.split('}')[-1] if '}' in marker.tag else marker.tag
                if mtag == 'marker':
                    for child in marker.iter():
                        marker_elements.add(child)

            # ----------------------------------------------------------------
            # 3-5. Per-element transforms
            # ----------------------------------------------------------------
            for elem in root.iter():
                if elem in marker_elements:
                    continue

                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

                if tag == 'marker':
                    continue

                # 3. Primitive shapes → path
                if tag in ('rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon'):
                    shape_to_path(elem)
                    tag = 'path'

                # 4. Path flattening / sampling
                if tag == 'path' and 'd' in elem.attrib:
                    classes = elem.attrib.get('class', '').split()
                    if 'curve' in classes:
                        elem.attrib['d'] = sample_path(
                            elem.attrib['d'], self.config.sample_points, scale, tx, ty
                        )
                    else:
                        elem.attrib['d'] = flatten_path(elem.attrib['d'], scale, tx, ty)

                # 5. Text coordinate / font-size scaling
                if tag == 'text':
                    for coord_attr in ('x', 'y'):
                        if coord_attr in elem.attrib:
                            try:
                                v = float(elem.attrib[coord_attr])
                                offset = tx if coord_attr == 'x' else ty
                                elem.attrib[coord_attr] = str(round(v * scale + offset))
                            except ValueError:
                                pass

                    if 'font-size' in elem.attrib:
                        try:
                            fs_str = elem.attrib['font-size']
                            fsm = re.search(r'([\d.]+)', fs_str)
                            if fsm:
                                new_fs = round(float(fsm.group(1)) * scale)
                                elem.attrib['font-size'] = re.sub(
                                    r'[\d.]+', str(new_fs), fs_str, count=1
                                )
                        except Exception:
                            pass

            # ----------------------------------------------------------------
            # 6-7. Tokenise colours and coordinates on the serialised string
            # ----------------------------------------------------------------
            svg_str = ET.tostring(root, encoding='unicode', method='xml')
            svg_str = colors_to_tokens(svg_str)
            svg_str = coords_to_tokens(svg_str, ts)

            return svg_str

        except Exception as e:
            raise ValueError(f"SVG encoding failed: {e}") from e
