import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt

from src.config import PSOConfig, AnimConfig
from src.functions import rosenbrock, rastrigin, ackley
from src.pso_core import run_pso_2d
from src.viz import make_quiver_gif


def run_single(name, func, bounds, pso, anim):
    result = run_pso_2d(
        func, bounds,
        n_particles=pso.n_particles,
        n_iters=pso.n_iters,
        w=pso.w,
        c1=pso.c1,
        c2=pso.c2,
        vel_damping=pso.vel_damping,
        seed=pso.seed
    )

    np.save(f"data/best_hist_{name}.npy", result.best_hist)

    make_quiver_gif(
        func,
        bounds,
        result,
        out_gif_path=f"outputs/pso_{name}.gif",
        title_prefix=f"PSO ({name})",
        anim=anim
    )

    print(f"[DONE] {name}")
    print("Final gbest:", result.final_gbest, "f =", result.final_gbest_val)

    return result.best_hist


def plot_convergence(ros, ras, ack):
    plt.figure()
    plt.plot(ros, label="Rosenbrock")
    plt.plot(ras, label="Rastrigin")
    plt.plot(ack, label="Ackley")
    plt.xlabel("Iteration")
    plt.ylabel("Global best fitness")
    plt.title("PSO Convergence Comparison")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/convergence_compare.png", dpi=200)
    plt.close()

    plt.figure()
    plt.semilogy(ros, label="Rosenbrock")
    plt.semilogy(ras, label="Rastrigin")
    plt.semilogy(ack, label="Ackley")
    plt.xlabel("Iteration")
    plt.ylabel("Global best fitness (log scale)")
    plt.title("PSO Convergence Comparison (log scale)")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/convergence_compare_log.png", dpi=200)
    plt.close()

    print("[DONE] convergence plots saved.")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    pso = PSOConfig()
    anim = AnimConfig()

    ros_hist = run_single("rosenbrock", rosenbrock, (-2, 2), pso, anim)
    ras_hist = run_single("rastrigin", rastrigin, (-5.12, 5.12), pso, anim)
    ack_hist = run_single("ackley", ackley, (-5, 5), pso, anim)

    plot_convergence(ros_hist, ras_hist, ack_hist)

    print("\nAll experiments completed successfully.")
