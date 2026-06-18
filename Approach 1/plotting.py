from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np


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
