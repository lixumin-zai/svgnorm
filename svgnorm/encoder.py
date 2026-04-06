import copy
import re
import xml.etree.ElementTree as ET
import numpy as np

from .config import SVGConfig
from ._utils import (
    shape_to_path,
    flatten_path,
    sample_path,
    split_subpaths,
    parse_transform,
    transform_flat_path,
    clamp_flat_path,
    simplify_flat_path,
    parse_style_attr,
    blend_with_white,
    coords_to_tokens,
    colors_to_tokens,
    sw_attrs_to_tokens,
)

# SVG presentation attributes that are inherited by child elements
_INHERIT_ATTRS = (
    'fill', 'stroke', 'stroke-width', 'stroke-opacity', 'fill-opacity',
    'opacity', 'font-size', 'font-family', 'text-anchor',
)
_SHAPE_TAGS = ('rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon')
_XLINK_HREF = '{http://www.w3.org/1999/xlink}href'


class SVGEncoder:
    """Encode standard SVG into normalised training text.

    Pipeline
    --------
    Pre-processing
      1. Inline style="" attributes → individual XML attrs on every element.
      2. Expand <use> → copies of referenced elements (with inherited transform).
      3. Push inheritable styles from <g> down to leaf elements; remove from <g>.
      4. Remove <defs> blocks.

    Per-element (main loop)
      5. Build cumulative transform map (SVG transforms on every ancestor).
      6. Fix canvas: viewBox → target_size × target_size.
      7. Primitive shapes → <path>.
      8. Flatten / sample paths in original coords, then apply full affine
         transform (SVG ancestry + normalisation). Apply Douglas-Peucker,
         then clamp to [0, target_size-1].
      9. Bake all transforms into coordinates; remove transform= attributes.
     10. Scale <text> positions and font-size via the affine matrix.
     11. Blend opacity / fill-opacity / stroke-opacity into solid colours.
     12. Tokenise stroke-width → <sw_N>.

    Post-processing
     13. Tokenise colours: #RRGGBB → <col_N>.
     14. Tokenise coordinates: integers → <loc_N>.
    """

    def __init__(self, config: SVGConfig | None = None):
        self.config = config or SVGConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, svg_code: str) -> str:
        try:
            ET.register_namespace('', "http://www.w3.org/2000/svg")
            root = ET.fromstring(svg_code)
            ts = self.config.target_size

            # 1. Compute normalisation matrix from viewBox / width / height
            M_norm = self._compute_norm_matrix(root, ts)

            # Pre-processing
            self._inline_styles(root)
            defs_map = self._collect_defs(root)
            self._expand_use(root, defs_map)
            self._push_group_styles(root, {})
            self._remove_defs(root)

            # Build cumulative SVG-transform map AFTER <use> expansion
            transform_map = self._build_transform_map(root)

            # Fix canvas
            root.attrib['viewBox'] = f"0 0 {ts} {ts}"
            root.attrib['width']   = str(ts)
            root.attrib['height']  = str(ts)

            # Collect elements inside <marker> (excluded from all transforms)
            marker_elems: set[ET.Element] = set()
            for el in root.iter():
                if (el.tag.split('}')[-1] if '}' in el.tag else el.tag) == 'marker':
                    for child in el.iter():
                        marker_elems.add(child)

            # Build parent map for subpath splitting
            parent_map: dict[ET.Element, ET.Element] = {
                child: parent for parent in root.iter() for child in parent
            }
            pending_splits: list[tuple[ET.Element, ET.Element, list[str]]] = []

            # Main loop
            for elem in root.iter():
                if elem in marker_elems:
                    continue

                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                if tag == 'marker':
                    continue

                # Combined transform: SVG ancestry transforms ∘ normalisation
                M_svg  = transform_map.get(elem, np.eye(3))
                M_full = M_norm @ M_svg
                elem.attrib.pop('transform', None)  # baked in

                # Shape → path
                if tag in _SHAPE_TAGS:
                    shape_to_path(elem)
                    tag = 'path'

                # Path processing
                if tag == 'path' and 'd' in elem.attrib:
                    classes = elem.attrib.get('class', '').split()
                    if 'curve' in classes:
                        flat_d = sample_path(elem.attrib['d'], self.config.sample_points)
                    else:
                        flat_d = flatten_path(elem.attrib['d'])

                    flat_d = transform_flat_path(flat_d, M_full)
                    flat_d = simplify_flat_path(flat_d, epsilon=1.5)
                    flat_d = clamp_flat_path(flat_d, ts - 1)

                    subpaths = split_subpaths(flat_d)
                    if len(subpaths) <= 1:
                        elem.attrib['d'] = flat_d
                    else:
                        parent = parent_map.get(elem)
                        if parent is not None:
                            pending_splits.append((parent, elem, subpaths))
                        else:
                            elem.attrib['d'] = flat_d

                # Text: scale position and font-size
                if tag == 'text':
                    self._transform_text(elem, M_full)

                # Opacity blending → solid colour
                self._apply_opacity(elem)

                # stroke-width: scale to 512-space (quantisation happens after serialisation)
                if 'stroke-width' in elem.attrib:
                    try:
                        sw_str = elem.attrib['stroke-width']
                        sw_num = float(re.search(r'[\d.]+', sw_str).group())
                        sw_scale = float(np.sqrt(abs(np.linalg.det(M_full[:2, :2]))))
                        elem.attrib['stroke-width'] = str(round(sw_num * sw_scale, 4))
                    except Exception:
                        pass

            # Apply subpath splits
            for parent, elem, subpaths in pending_splits:
                idx = list(parent).index(elem)
                elem.attrib['d'] = subpaths[0]
                for i, sub_d in enumerate(subpaths[1:], 1):
                    new_path = ET.Element('path')
                    new_path.attrib = dict(elem.attrib)
                    new_path.attrib['d'] = sub_d
                    parent.insert(idx + i, new_path)

            # Serialise and tokenise
            svg_str = ET.tostring(root, encoding='unicode', method='xml')
            svg_str = colors_to_tokens(svg_str)
            svg_str = sw_attrs_to_tokens(svg_str)
            svg_str = coords_to_tokens(svg_str, ts - 1)
            return svg_str

        except Exception as e:
            raise ValueError(f"SVG encoding failed: {e}") from e

    # ------------------------------------------------------------------
    # Normalisation matrix
    # ------------------------------------------------------------------

    def _compute_norm_matrix(self, root: ET.Element, ts: int) -> np.ndarray:
        orig_w, orig_h = float(ts), float(ts)
        min_x, min_y  = 0.0, 0.0

        viewbox = root.attrib.get('viewBox')
        if viewbox:
            try:
                parts = list(map(float, viewbox.replace(',', ' ').split()))
                if len(parts) == 4:
                    min_x, min_y, orig_w, orig_h = parts
            except ValueError:
                pass
        else:
            for dim, attr in ((orig_w, 'width'), (orig_h, 'height')):
                m = re.search(r'([\d.]+)', root.attrib.get(attr, str(ts)))
                if m:
                    if attr == 'width':
                        orig_w = float(m.group(1))
                    else:
                        orig_h = float(m.group(1))

        if orig_w > 0 and orig_h > 0:
            scale = min(ts / orig_w, ts / orig_h)
            tx = (ts - orig_w * scale) / 2 - min_x * scale
            ty = (ts - orig_h * scale) / 2 - min_y * scale
        else:
            scale, tx, ty = 1.0, 0.0, 0.0

        return np.array([[scale, 0, tx], [0, scale, ty], [0, 0, 1]], dtype=float)

    # ------------------------------------------------------------------
    # Pre-processing helpers
    # ------------------------------------------------------------------

    def _inline_styles(self, root: ET.Element) -> None:
        """Convert style="prop:val;..." to individual XML attributes on every element."""
        for elem in root.iter():
            if 'style' not in elem.attrib:
                continue
            for prop, val in parse_style_attr(elem.attrib.pop('style')).items():
                if prop not in elem.attrib:  # don't override explicit attrs
                    elem.attrib[prop] = val

    def _collect_defs(self, root: ET.Element) -> dict[str, ET.Element]:
        """Build id → element map from all elements that have an id attribute."""
        return {el.attrib['id']: el for el in root.iter() if 'id' in el.attrib}

    def _expand_use(self, root: ET.Element,
                    defs_map: dict[str, ET.Element]) -> None:
        """Replace <use href="#id"> with deep-copied referenced elements."""
        for parent in list(root.iter()):
            replacements: list[tuple[int, ET.Element, ET.Element]] = []
            for i, child in enumerate(list(parent)):
                tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
                if tag != 'use':
                    continue
                href = child.attrib.get('href') or child.attrib.get(_XLINK_HREF, '')
                if not href.startswith('#'):
                    continue
                ref = defs_map.get(href[1:])
                if ref is None:
                    continue
                replacements.append((i, child, ref))

            for i, use_elem, ref_elem in reversed(replacements):
                clone = copy.deepcopy(ref_elem)
                clone.attrib.pop('id', None)  # avoid duplicate ids

                # Build transform: use[transform] → translate(x,y) → ref[transform]
                parts = []
                if 'transform' in use_elem.attrib:
                    parts.append(use_elem.attrib['transform'])
                x = use_elem.attrib.get('x', '0')
                y = use_elem.attrib.get('y', '0')
                if x != '0' or y != '0':
                    parts.append(f"translate({x},{y})")
                if 'transform' in clone.attrib:
                    parts.append(clone.attrib['transform'])
                if parts:
                    clone.attrib['transform'] = ' '.join(parts)

                # Inherit non-positional attributes from <use>
                skip = {'href', _XLINK_HREF, 'x', 'y', 'transform', 'id'}
                for attr, val in use_elem.attrib.items():
                    if attr not in skip and attr not in clone.attrib:
                        clone.attrib[attr] = val

                parent.remove(use_elem)
                parent.insert(i, clone)

    def _push_group_styles(self, elem: ET.Element,
                           inherited: dict[str, str]) -> None:
        """Recursively push inheritable styles from <g> to leaf elements."""
        tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag

        # Compute this element's effective styles
        effective = {**inherited}
        for attr in _INHERIT_ATTRS:
            if attr in elem.attrib:
                effective[attr] = elem.attrib[attr]

        # Apply to non-group leaf elements (don't override own attrs)
        if tag != 'g':
            for attr, val in effective.items():
                if attr not in elem.attrib:
                    elem.attrib[attr] = val

        # For <g>: strip style attrs (pushed to children; keep id/transform/class)
        if tag == 'g':
            for attr in _INHERIT_ATTRS:
                elem.attrib.pop(attr, None)

        for child in elem:
            self._push_group_styles(child, effective)

    def _remove_defs(self, root: ET.Element) -> None:
        """Remove all <defs> elements from the tree."""
        for parent in list(root.iter()):
            for child in list(parent):
                ctag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
                if ctag == 'defs':
                    parent.remove(child)

    def _build_transform_map(self, root: ET.Element) -> dict[ET.Element, np.ndarray]:
        """Map each element to its cumulative SVG transform (ancestor chain)."""
        result: dict[ET.Element, np.ndarray] = {}

        def _walk(elem: ET.Element, parent_matrix: np.ndarray) -> None:
            m = parent_matrix
            if 'transform' in elem.attrib:
                m = parent_matrix @ parse_transform(elem.attrib['transform'])
            result[elem] = m
            for child in elem:
                _walk(child, m)

        _walk(root, np.eye(3))
        return result

    # ------------------------------------------------------------------
    # Per-element helpers
    # ------------------------------------------------------------------

    def _transform_text(self, elem: ET.Element, M: np.ndarray) -> None:
        """Scale <text> position and font-size using the affine matrix M."""
        for attr in ('x', 'y'):
            if attr in elem.attrib:
                try:
                    v = float(elem.attrib[attr])
                    pt = M @ np.array([v if attr == 'x' else 0.0,
                                       v if attr == 'y' else 0.0,
                                       1.0])
                    elem.attrib[attr] = str(round(pt[0] if attr == 'x' else pt[1]))
                except (ValueError, TypeError):
                    pass

        if 'font-size' in elem.attrib:
            try:
                fs_str = elem.attrib['font-size']
                fsm = re.search(r'([\d.]+)', fs_str)
                if fsm:
                    fs_scale = float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))
                    new_fs = round(float(fsm.group(1)) * fs_scale)
                    elem.attrib['font-size'] = re.sub(r'[\d.]+', str(new_fs),
                                                       fs_str, count=1)
            except Exception:
                pass

    def _apply_opacity(self, elem: ET.Element) -> None:
        """Blend fill-opacity / stroke-opacity / opacity into solid hex colours."""
        try:
            opacity        = float(elem.attrib.pop('opacity',        1))
        except (ValueError, TypeError):
            opacity        = 1.0
            elem.attrib.pop('opacity', None)
        try:
            fill_opacity   = float(elem.attrib.pop('fill-opacity',   1))
        except (ValueError, TypeError):
            fill_opacity   = 1.0
            elem.attrib.pop('fill-opacity', None)
        try:
            stroke_opacity = float(elem.attrib.pop('stroke-opacity', 1))
        except (ValueError, TypeError):
            stroke_opacity = 1.0
            elem.attrib.pop('stroke-opacity', None)

        eff_fill   = opacity * fill_opacity
        eff_stroke = opacity * stroke_opacity

        if eff_fill < 1.0 and 'fill' in elem.attrib:
            elem.attrib['fill'] = blend_with_white(elem.attrib['fill'], eff_fill)
        if eff_stroke < 1.0 and 'stroke' in elem.attrib:
            elem.attrib['stroke'] = blend_with_white(elem.attrib['stroke'], eff_stroke)
