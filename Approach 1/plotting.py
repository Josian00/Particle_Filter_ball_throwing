from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider


def reorder_estimate_step(current_estimate, previous_estimate):
    n_balls = current_estimate.shape[0]

    best_perm = None
    best_cost = np.inf

    for perm in permutations(range(n_balls)):
        reordered = current_estimate[list(perm)]
        total_cost = np.sum((reordered[:, :2] - previous_estimate[:, :2]) ** 2)

        if total_cost < best_cost:
            best_cost = total_cost
            best_perm = perm

    return current_estimate[list(best_perm)]


def reorder_estimates_over_time(estimates):
    reordered = np.empty_like(estimates)
    reordered[0] = estimates[0]

    for t in range(1, len(estimates)):
        reordered[t] = reorder_estimate_step(estimates[t], reordered[t - 1])

    return reordered


def plot_particle_filter_results(
    times,
    true_states,
    measurements,
    measurement_available,
    estimates,
    particle_history,
    title="Particle Filter for Multiple Balls",
    measurements_true=None,
    particle_stride=10,
    max_particles_to_plot=5000,
):
    estimates_reordered = reorder_estimates_over_time(estimates)

    if measurements_true is not None:
        measurements_to_plot = measurements_true
    else:
        measurements_to_plot = measurements

    n_balls = true_states.shape[1]

    true_cmap = plt.get_cmap("tab10")
    pred_cmap = plt.get_cmap("Dark2")

    true_colors = [true_cmap(i % true_cmap.N) for i in range(n_balls)]
    pred_colors = [pred_cmap(i % pred_cmap.N) for i in range(n_balls)]

    plt.figure(figsize=(10, 6))

    for b in range(n_balls):
        true_color = true_colors[b]
        pred_color = pred_colors[b]

        plt.plot(
            true_states[:, b, 0],
            true_states[:, b, 1],
            label=f"True trajectory ball {b + 1}",
            linewidth=2,
            color=true_color,
        )

        valid_b = ~np.isnan(measurements_to_plot[:, b, 0])
        plt.scatter(
            measurements_to_plot[valid_b, b, 0],
            measurements_to_plot[valid_b, b, 1],
            label=f"Measurements ball {b + 1}",
            s=20,
            alpha=0.6,
            color=true_color,
        )

        plt.plot(
            estimates_reordered[:, b, 0],
            estimates_reordered[:, b, 1],
            label=f"Prediction {b + 1}",
            linewidth=2,
            linestyle="--",
            color=pred_color,
        )

    # Particle clouds über mehrere Zeitpunkte
    for k in range(0, len(particle_history), particle_stride):
        particles_k = particle_history[k]

        if len(particles_k) > max_particles_to_plot:
            idx = np.random.choice(
                len(particles_k), max_particles_to_plot, replace=False
            )
            particles_k = particles_k[idx]

        for b in range(n_balls):
            plt.scatter(
                particles_k[:, b, 0],
                particles_k[:, b, 1],
                s=3,
                alpha=0.03,
                color=pred_colors[b],
            )

    plt.axhline(0.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def animate_particle_filter_results(
    times,
    true_states,
    measurements,
    measurement_available,
    estimates,
    particle_history,
    title="Particle Filter for Multiple Balls",
    measurements_true=None,
    max_particles_to_plot=3000,
    interval=100,
    save_path=None,
    fps=10,
):
    estimates_reordered = reorder_estimates_over_time(estimates)

    if measurements_true is not None:
        measurements_to_plot = measurements_true
    else:
        measurements_to_plot = measurements

    n_balls = true_states.shape[1]
    true_cmap = plt.get_cmap("tab10")
    pred_cmap = plt.get_cmap("Dark2")
    true_colors = [true_cmap(i % true_cmap.N) for i in range(n_balls)]
    pred_colors = [pred_cmap(i % pred_cmap.N) for i in range(n_balls)]
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(bottom=0.22)
    x_all = np.concatenate(
        [
            true_states[:, :, 0].reshape(-1),
            estimates_reordered[:, :, 0].reshape(-1),
            measurements_to_plot[:, :, 0][~np.isnan(measurements_to_plot[:, :, 0])],
        ]
    )
    y_all = np.concatenate(
        [
            true_states[:, :, 1].reshape(-1),
            estimates_reordered[:, :, 1].reshape(-1),
            measurements_to_plot[:, :, 1][~np.isnan(measurements_to_plot[:, :, 1])],
        ]
    )
    ax.set_xlim(np.min(x_all) - 2.0, np.max(x_all) + 2.0)
    ax.set_ylim(min(-1.0, np.min(y_all) - 2.0), np.max(y_all) + 2.0)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.grid(True)
    true_lines = []
    estimate_lines = []
    true_points = []
    estimate_points = []
    measurement_points = []
    particle_scatters = []
    for b in range(n_balls):
        (true_line,) = ax.plot(
            [],
            [],
            color=true_colors[b],
            linewidth=2,
            label=f"True trajectory ball {b + 1}",
        )
        (estimate_line,) = ax.plot(
            [],
            [],
            color=pred_colors[b],
            linewidth=2,
            linestyle="--",
            label=f"Prediction {b + 1}",
        )
        (true_point,) = ax.plot([], [], "o", color=true_colors[b], markersize=8)
        (estimate_point,) = ax.plot([], [], "x", color=pred_colors[b], markersize=8)
        (measurement_point,) = ax.plot(
            [], [], "s", color=true_colors[b], markersize=6, alpha=0.8
        )
        particle_scatter = ax.scatter([], [], s=3, alpha=0.05, color=pred_colors[b])
        true_lines.append(true_line)
        estimate_lines.append(estimate_line)
        true_points.append(true_point)
        estimate_points.append(estimate_point)
        measurement_points.append(measurement_point)
        particle_scatters.append(particle_scatter)
    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")
    ax.legend()
    state = {
        "frame": 0,
        "paused": False,
        "updating_slider": False,
    }
    rng_vis = np.random.default_rng(12345)
    def draw_frame(frame):
        particles_k = particle_history[frame]
        if len(particles_k) > max_particles_to_plot:
            idx = rng_vis.choice(
                len(particles_k), max_particles_to_plot, replace=False
            )
            particles_k = particles_k[idx]
        for b in range(n_balls):
            true_lines[b].set_data(
                true_states[: frame + 1, b, 0],
                true_states[: frame + 1, b, 1],
            )
            estimate_lines[b].set_data(
                estimates_reordered[: frame + 1, b, 0],
                estimates_reordered[: frame + 1, b, 1],
            )
            true_points[b].set_data(
                [true_states[frame, b, 0]],
                [true_states[frame, b, 1]],
            )
            estimate_points[b].set_data(
                [estimates_reordered[frame, b, 0]],
                [estimates_reordered[frame, b, 1]],
            )
            if not np.any(np.isnan(measurements_to_plot[frame, b])):
                measurement_points[b].set_data(
                    [measurements_to_plot[frame, b, 0]],
                    [measurements_to_plot[frame, b, 1]],
                )
            else:
                measurement_points[b].set_data([], [])
            particle_scatters[b].set_offsets(particles_k[:, b, :2])
        time_text.set_text(f"t = {times[frame]:.2f} s | frame = {frame}")
        ax.set_title(title)
    def update(_):
        if state["paused"]:
            return []
        frame = state["frame"]
        draw_frame(frame)
        state["updating_slider"] = True
        frame_slider.set_val(frame)
        state["updating_slider"] = False
        state["frame"] += 1
        if state["frame"] >= len(times):
            state["frame"] = 0
        return []
    anim = FuncAnimation(
        fig,
        update,
        interval=interval,
        blit=False,
        cache_frame_data=False,
    )
    ax_frame = fig.add_axes([0.15, 0.10, 0.50, 0.03])
    frame_slider = Slider(
        ax=ax_frame,
        label="Frame",
        valmin=0,
        valmax=len(times) - 1,
        valinit=0,
        valstep=1,
    )
    ax_speed = fig.add_axes([0.15, 0.05, 0.50, 0.03])
    speed_slider = Slider(
        ax=ax_speed,
        label="Speed [ms]",
        valmin=20,
        valmax=500,
        valinit=interval,
        valstep=10,
    )
    ax_play = fig.add_axes([0.70, 0.08, 0.10, 0.05])
    btn_play = Button(ax_play, "Pause")
    ax_restart = fig.add_axes([0.82, 0.08, 0.10, 0.05])
    btn_restart = Button(ax_restart, "Restart")
    def on_slider_change(val):
        if state["updating_slider"]:
            return
        state["frame"] = int(frame_slider.val)
        draw_frame(state["frame"])
        fig.canvas.draw_idle()
    frame_slider.on_changed(on_slider_change)
    def on_speed_change(val):
        anim.event_source.interval = int(speed_slider.val)
    speed_slider.on_changed(on_speed_change)
    def on_play_clicked(event):
        state["paused"] = not state["paused"]
        if state["paused"]:
            anim.pause()
            btn_play.label.set_text("Play")
        else:
            anim.resume()
            btn_play.label.set_text("Pause")
        fig.canvas.draw_idle()
    btn_play.on_clicked(on_play_clicked)
    def on_restart_clicked(event):
        state["frame"] = 0
        frame_slider.set_val(0)
        draw_frame(0)
        fig.canvas.draw_idle()
    btn_restart.on_clicked(on_restart_clicked)
    draw_frame(0)
    plt.show()
    return anim
