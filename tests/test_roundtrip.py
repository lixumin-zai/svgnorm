import re
import pytest
from pathlib import Path

from svgnorm import SVGEncoder, SVGDecoder, SVGConfig

DATA_DIR = Path(__file__).parent.parent / "data" / "test_data"
TEST_FILES = [p for p in DATA_DIR.glob("physics_0*.svg")
              if DATA_DIR.exists() and '_normalized' not in p.name]


def _load(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Token presence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("svg_file", TEST_FILES, ids=lambda p: p.name)
def test_encode_produces_loc_tokens(svg_file):
    enc = SVGEncoder()
    result = enc.encode(_load(svg_file))
    assert "<loc_" in result, "Expected coordinate tokens in encoded output"


@pytest.mark.parametrize("svg_file", TEST_FILES, ids=lambda p: p.name)
def test_encode_produces_col_tokens_if_colors_present(svg_file):
    svg = _load(svg_file)
    enc = SVGEncoder()
    result = enc.encode(svg)
    # Only assert col tokens if source had hex colors
    if re.search(r'(?:fill|stroke)="#[0-9a-fA-F]{3,6}"', svg):
        assert "<col_" in result


# ---------------------------------------------------------------------------
# Decode reverses tokens
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("svg_file", TEST_FILES, ids=lambda p: p.name)
def test_decode_removes_all_tokens(svg_file):
    enc = SVGEncoder()
    dec = SVGDecoder()
    encoded = enc.encode(_load(svg_file))
    decoded = dec.decode(encoded)
    assert "<loc_" not in decoded
    assert "<col_" not in decoded


@pytest.mark.parametrize("svg_file", TEST_FILES, ids=lambda p: p.name)
def test_decoded_is_valid_svg(svg_file):
    import xml.etree.ElementTree as ET
    enc = SVGEncoder()
    dec = SVGDecoder()
    decoded = dec.decode(enc.encode(_load(svg_file)))
    # Must parse without exception
    ET.fromstring(decoded)


# ---------------------------------------------------------------------------
# Config propagation
# ---------------------------------------------------------------------------

def test_custom_target_size():
    if not TEST_FILES:
        pytest.skip("No test data found")
    cfg = SVGConfig(target_size=256)
    enc = SVGEncoder(cfg)
    result = enc.encode(_load(TEST_FILES[0]))
    # All loc tokens must be <= 256
    for tok in re.findall(r'<loc_(\d+)>', result):
        assert int(tok) <= 256


# ---------------------------------------------------------------------------
# Unit: color token roundtrip
# ---------------------------------------------------------------------------

def test_color_token_roundtrip():
    from svgnorm._utils import color_to_token, token_to_color
    original = "#ff0000"
    token = color_to_token(original)
    assert token.startswith("<col_")
    restored = token_to_color(token)
    # Restored colour should be close (quantised to 16-level per channel)
    assert restored.startswith("#")
    r = int(restored[1:3], 16)
    assert 240 <= r <= 255  # 0xf0


def test_color_token_black_white():
    from svgnorm._utils import color_to_token, token_to_color
    assert token_to_color(color_to_token("#000000")) == "#000000"
    assert token_to_color(color_to_token("#ffffff")) == "#f0f0f0"  # quantised


# ---------------------------------------------------------------------------
# Unit: coord token roundtrip
# ---------------------------------------------------------------------------

def test_coord_token_roundtrip():
    from svgnorm._utils import coords_to_tokens, tokens_to_coords
    svg = '<path d="M 10 20 L 30 40"/>'
    tokenised = coords_to_tokens(svg)
    assert "<loc_10>" in tokenised
    assert "<loc_20>" in tokenised
    restored = tokens_to_coords(tokenised)
    assert "10" in restored
    assert "<loc_" not in restored
