import numpy as np
from particle_filter import ParticleFilterNBalls
from plotting import plot_particle_filter_results, animate_particle_filter_results
from simulation import generate_measurements, generate_time_grid, simulate_true_states


def main():
    SEED = 42

    NUM_PARTICLES = 100000
    G = 9.81

    T_MAX = 5.0
    DT_MIN = 0.05
    DT_MAX = 0.08

    MEASUREMENT_NOISE_STD = 1.0
    PROCESS_NOISE_POS_STD = 0.6
    PROCESS_NOISE_VEL_STD = 0.1

    INIT_X_RANGE = (-25.0, 25.0)
    INIT_Y_RANGE = (0.0, 25.0)
    INIT_VX_RANGE = (0.0, 25.0)
    INIT_VY_RANGE = (0.0, 25.0)

    DROPOUT_START = 2.0
    DROPOUT_END = 2.5

    rng = np.random.default_rng(SEED)

    true_initial_states = np.array(
        [
            [5.0, 2.0, 12.0, 18.0],
            [20.0, 1.5, 10.0, 20.0],
            [12.0, 3.0, 7.0, 10.0],
            [-8.0, 3.0, 5.0, 12.0],
        ]
    )

    N_BALLS = true_initial_states.shape[0]

    times = generate_time_grid(T_MAX, DT_MIN, DT_MAX, rng)

    true_states = simulate_true_states(
        times=times, initial_states=true_initial_states, g=G
    )

    measurements, measurement_available, measurements_true = generate_measurements(
        times=times,
        true_states=true_states,
        measurement_noise_std=MEASUREMENT_NOISE_STD,
        dropout_start=DROPOUT_START,
        dropout_end=DROPOUT_END,
        rng=rng,
    )

    pf = ParticleFilterNBalls(
        num_particles=NUM_PARTICLES,
        g=G,
        measurement_noise_std=MEASUREMENT_NOISE_STD,
        process_noise_pos_std=PROCESS_NOISE_POS_STD,
        process_noise_vel_std=PROCESS_NOISE_VEL_STD,
        init_x_range=INIT_X_RANGE,
        init_y_range=INIT_Y_RANGE,
        init_vx_range=INIT_VX_RANGE,
        init_vy_range=INIT_VY_RANGE,
        rng=rng,
        n_balls=N_BALLS,
    )

    estimates = []
    particle_history = []

    for k in range(len(times)):
        current_valid = not np.any(np.isnan(measurements[k]))
        prev_valid = not np.any(np.isnan(measurements[k - 1])) if k > 0 else False
        if k > 0:
            dt = times[k] - times[k - 1]
            if current_valid and prev_valid:
                pf.resample()
            pf.predict(dt)

        pf.update(measurements[k])
        estimates.append(pf.estimate())
        particle_history.append(pf.particles.copy())

    estimates = np.array(estimates)

    print("Final true state:")
    print(true_states[-1])
    print("Final estimated state:")
    print(estimates[-1])

    plot_particle_filter_results(
        times=times,
        true_states=true_states,
        measurements=measurements,
        measurement_available=measurement_available,
        estimates=estimates,
        particle_history=particle_history,
        title="Particle Filter for Multiple Balls",
        measurements_true=measurements_true,
    )
    animate_particle_filter_results(
    times=times,
    true_states=true_states,
    measurements=measurements,
    measurement_available=measurement_available,
    estimates=estimates,
    particle_history=particle_history,
    title="Particle Filter for Multiple Balls",
    measurements_true=measurements_true,
    max_particles_to_plot=2000,
    interval=80,
    save_path="particle_filter.gif",  # optional
    fps=12,
)


if __name__ == "__main__":
    main()
