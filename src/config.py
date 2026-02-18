
from dataclasses import dataclass

@dataclass(frozen=True)
class PSOConfig:
    n_particles: int = 30
    n_iters: int = 200
    w: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    vel_damping: float = 0.5
    seed: int = 42

@dataclass(frozen=True)
class AnimConfig:
    interval_ms: int = 100
    fps: int = 10
    contour_levels: int = 35
    contour_alpha: float = 0.9
    arrow_scale: float = 2.5
    figsize: tuple = (7, 6)
