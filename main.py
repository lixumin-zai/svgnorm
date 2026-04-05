from pathlib import Path
from svgnorm import SVGEncoder, SVGDecoder, SVGConfig

if __name__ == '__main__':
    config = SVGConfig(target_size=512, sample_points=100)
    encoder = SVGEncoder(config)
    decoder = SVGDecoder(config)

    src = Path('data/test_data/physics_005.svg')
    svg_code = src.read_text(encoding='utf-8')

    encoded = encoder.encode(svg_code)
    print("=== Encoded (first 500 chars) ===")
    print(encoded[:500])

    decoded = decoder.decode(encoded)
    print("\n=== Decoded (first 500 chars) ===")
    print(decoded[:500])

    out = Path('data/test_data/physics_005_normalized.svg')
    out.write_text(encoded, encoding='utf-8')
    print(f"\nSaved to {out}")
