
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

def make_quiver_gif(f, bounds, result, out_gif_path, title_prefix, anim):
    low, high = bounds

    xx = np.linspace(low, high, 320)
    yy = np.linspace(low, high, 320)
    X, Y = np.meshgrid(xx, yy)
    Z = f(np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(X.shape)

    fig, ax = plt.subplots(figsize=anim.figsize)
    cs = ax.contour(X, Y, Z, levels=anim.contour_levels, alpha=anim.contour_alpha)
    plt.colorbar(cs, ax=ax)

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    particles, = ax.plot([], [], linestyle="None", marker="x", markersize=7)

    pts0 = result.x_traj[0]
    vel0 = result.v_traj[0]

    Q = ax.quiver(
        pts0[:, 0], pts0[:, 1],
        vel0[:, 0] / anim.arrow_scale,
        vel0[:, 1] / anim.arrow_scale
    )

    def init():
        particles.set_data([], [])
        return particles, Q

    def update(frame):
        pts = result.x_traj[frame]
        vel = result.v_traj[frame]

        particles.set_data(pts[:, 0], pts[:, 1])
        Q.set_offsets(pts[:, :2])
        Q.set_UVC(vel[:, 0] / anim.arrow_scale,
                  vel[:, 1] / anim.arrow_scale)
        ax.set_title(f"{title_prefix} iter {frame}")
        return particles, Q

    ani = FuncAnimation(fig, update,
                        frames=len(result.x_traj),
                        init_func=init,
                        interval=anim.interval_ms,
                        blit=True)

    ani.save(out_gif_path, writer=PillowWriter(fps=anim.fps))
    plt.close(fig)
