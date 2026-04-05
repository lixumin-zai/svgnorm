from dataclasses import dataclass


@dataclass
class SVGConfig:
    target_size: int = 512
    sample_points: int = 100  # number of sample points for class="curve" paths
