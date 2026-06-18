import numpy as np


def generate_time_grid(t_max, dt_min, dt_max, rng):
    times = [0.0]
    while times[-1] < t_max:
        dt = rng.uniform(dt_min, dt_max)
        times.append(times[-1] + dt)
    return np.array(times)


def simulate_true_states(times, initial_states, g):
    n_balls = initial_states.shape[0]
    states = []

    x0 = initial_states[:, 0]
    y0 = initial_states[:, 1]
    vx0 = initial_states[:, 2]
    vy0 = initial_states[:, 3]

    # Exakte Aufprallzeiten aus y(t) = y0 + vy0*t - 0.5*g*t^2 = 0
    discriminant = vy0**2 - 4 * (-0.5 * g) * y0
    impact_times = (-vy0 - np.sqrt(discriminant)) / (2 * (-0.5 * g))
    impact_x = x0 + vx0 * impact_times

    for t in times:
        state_t = np.zeros((n_balls, 4))

        flying = t < impact_times

        # Solange der Ball fliegt: normale Ballistik
        state_t[flying, 0] = x0[flying] + vx0[flying] * t
        state_t[flying, 1] = y0[flying] + vy0[flying] * t - 0.5 * g * t**2
        state_t[flying, 2] = vx0[flying]
        state_t[flying, 3] = vy0[flying] - g * t

        # Nach Aufprall: Ball bleibt am exakten Aufprallpunkt stehen
        state_t[~flying, 0] = impact_x[~flying]
        state_t[~flying, 1] = 0.0
        state_t[~flying, 2] = 0.0
        state_t[~flying, 3] = 0.0

        states.append(state_t)

    return np.array(states)


def generate_measurements(
    times, true_states, measurement_noise_std, dropout_start, dropout_end, rng
):
    n_times = len(times)
    n_balls = true_states.shape[1]

    measurements = []
    measurements_true = []
    available = []

    for k in range(n_times):
        t = times[k]
        state_t = true_states[k]

        in_dropout = dropout_start <= t <= dropout_end

        measurement_t = np.full((n_balls, 2), np.nan)
        measurement_true = np.full((n_balls, 2), np.nan)
        available_t = np.zeros(n_balls, dtype=bool)

        if not in_dropout:
            for b in range(n_balls):
                measurement_t[b] = state_t[b, :2] + rng.normal(
                    0, measurement_noise_std, size=2
                )
                available_t[b] = True

            measurement_true = measurement_t.copy()
            valid_idx = np.where(available_t)[0]
            if len(valid_idx) > 1:
                perm = rng.permutation(len(valid_idx))
                measurement_t[valid_idx] = measurement_t[valid_idx][perm]

        measurements.append(measurement_t)
        measurements_true.append(measurement_true)
        available.append(available_t)

    return (
        np.array(measurements),
        np.array(available, dtype=bool),
        np.array(measurements_true),
    )
