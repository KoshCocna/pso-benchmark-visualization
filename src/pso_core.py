
import numpy as np
from dataclasses import dataclass

@dataclass
class PSOResult:
    best_hist: np.ndarray
    x_traj: np.ndarray
    v_traj: np.ndarray
    gbest_traj: np.ndarray
    final_gbest: np.ndarray
    final_gbest_val: float

def run_pso_2d(f, bounds, n_particles=30, n_iters=200,
               w=0.7, c1=1.5, c2=1.5,
               vel_damping=0.5, seed=42):

    rng = np.random.default_rng(seed)
    low, high = bounds

    x = rng.uniform(low, high, size=(n_particles, 2))
    v = rng.uniform(-(high-low), (high-low), size=(n_particles, 2)) * 0.15

    pbest = x.copy()
    pbest_val = f(pbest)

    gbest_idx = np.argmin(pbest_val)
    gbest = pbest[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    best_hist = [gbest_val]
    x_traj = [x.copy()]
    v_traj = [v.copy()]
    gbest_traj = [gbest.copy()]

    for _ in range(n_iters):
        r1 = rng.random((n_particles, 2))
        r2 = rng.random((n_particles, 2))

        v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        v *= vel_damping
        x = x + v

        x = np.clip(x, low, high)

        fx = f(x)

        improved = fx < pbest_val
        pbest[improved] = x[improved]
        pbest_val[improved] = fx[improved]

        cur_best_idx = np.argmin(pbest_val)
        if pbest_val[cur_best_idx] < gbest_val:
            gbest_val = pbest_val[cur_best_idx]
            gbest = pbest[cur_best_idx].copy()

        best_hist.append(gbest_val)
        x_traj.append(x.copy())
        v_traj.append(v.copy())
        gbest_traj.append(gbest.copy())

    return PSOResult(
        np.array(best_hist),
        np.array(x_traj),
        np.array(v_traj),
        np.array(gbest_traj),
        gbest,
        gbest_val
    )
