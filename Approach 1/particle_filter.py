# from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


class ParticleFilterNBalls:
    def __init__(
        self,
        num_particles,
        g,
        measurement_noise_std,
        process_noise_pos_std,
        process_noise_vel_std,
        init_x_range,
        init_y_range,
        init_vx_range,
        init_vy_range,
        rng,
        n_balls,
    ):
        self.num_particles = num_particles
        self.g = g
        self.measurement_noise_std = measurement_noise_std
        self.process_noise_pos_std = process_noise_pos_std
        self.process_noise_vel_std = process_noise_vel_std
        self.rng = rng
        self.n_balls = n_balls

        self.particles = np.zeros((num_particles, n_balls, 4))
        self.weights = np.ones(num_particles) / num_particles

        self.particles[:, :, 0] = rng.uniform(
            *init_x_range, size=(num_particles, n_balls)
        )
        self.particles[:, :, 1] = rng.uniform(
            *init_y_range, size=(num_particles, n_balls)
        )
        self.particles[:, :, 2] = rng.uniform(
            *init_vx_range, size=(num_particles, n_balls)
        )
        self.particles[:, :, 3] = rng.uniform(
            *init_vy_range, size=(num_particles, n_balls)
        )

    def predict(self, dt):
        self.particles[:, :, 0] += self.particles[:, :, 2] * dt + self.rng.normal(
            0, self.process_noise_pos_std, size=(self.num_particles, self.n_balls)
        )
        self.particles[:, :, 1] += (
            self.particles[:, :, 3] * dt
            - 0.5 * self.g * dt**2
            + self.rng.normal(
                0, self.process_noise_pos_std, size=(self.num_particles, self.n_balls)
            )
        )
        self.particles[:, :, 2] += self.rng.normal(
            0, self.process_noise_vel_std, size=(self.num_particles, self.n_balls)
        )
        self.particles[:, :, 3] += -self.g * dt + self.rng.normal(
            0, self.process_noise_vel_std, size=(self.num_particles, self.n_balls)
        )
        ground_mask = self.particles[:, :, 1] <= 0.0
        self.particles[:, :, 1][ground_mask] = 0.0
        self.particles[:, :, 2][ground_mask] = 0.0
        self.particles[:, :, 3][ground_mask] = 0.0

    # def update(self, measurement):
    #     if np.any(np.isnan(measurement)):
    #         return
    #     sigma_sq = self.measurement_noise_std**2
    #     likelihoods = np.zeros(self.num_particles)

    #     for i in range(self.num_particles):
    #         predicted_positions = self.particles[i, :, :2]
    #         best_dist_sq = np.inf

    #         for perm in permutations(range(self.n_balls)):
    #             dist_sq = 0.0
    #             for j in range(self.n_balls):
    #                 diff = predicted_positions[j] - measurement[perm[j]]
    #                 dist_sq += np.sum(diff**2)

    #             if dist_sq < best_dist_sq:
    #                 best_dist_sq = dist_sq

    #         likelihoods[i] = np.exp(-0.5 * best_dist_sq / sigma_sq)

    #     self.weights *= likelihoods
    #     self.weights /= np.sum(self.weights)

    def update(self, measurement):
        if np.any(np.isnan(measurement)):
            return

        measurement = np.asarray(measurement)
        sigma_sq = self.measurement_noise_std**2

        n_particles = self.num_particles

        pred_all = self.particles[:, :, :2]

        diff_all = pred_all[:, :, None, :] - measurement[None, None, :, :]
        cost_sq_all = np.sum(diff_all**2, axis=3)

        best_dist_sq = np.zeros(n_particles)
        for i in range(n_particles):
            row_idx, col_idx = linear_sum_assignment(cost_sq_all[i])
            best_dist_sq[i] = cost_sq_all[i][row_idx, col_idx].sum()

        log_likelihoods = -0.5 * best_dist_sq / sigma_sq
        likelihoods = np.exp(log_likelihoods)

        self.weights *= likelihoods

        weight_sum = np.sum(self.weights)
        if weight_sum > 0:
            self.weights /= weight_sum
        else:
            self.weights = np.ones(n_particles) / n_particles

    def estimate(self):
        # return np.average(self.particles, weights=self.weights, axis=0)
        # return self.particles[np.argmax(self.weights)].copy()
        # est = np.average(self.particles, axis=0, weights=self.weights)
        particles = self.particles  # (N, n_balls, 4)
        weights = self.weights  # (N,)

        N, n_balls, _ = particles.shape

        # Alle (x, y) Positionen: (N * n_balls, 2)
        positions = particles[:, :, :2].reshape(-1, 2)
        w = np.repeat(weights, n_balls)  # (N * n_balls,)

        km = KMeans(n_clusters=n_balls, random_state=int(self.rng.integers(0, 2**31)))
        km.fit(positions, sample_weight=w)

        centers = km.cluster_centers_  # (n_balls, 2)

        # Erweitere auf (n_balls, 4) mit Dummy-Velocities = 0
        est = np.zeros((n_balls, 4))
        est[:, :2] = centers
        est[:, 2:] = 0.0
        return est

    def resample(self):
        cumulative_sum = np.cumsum(self.weights)
        cumulative_sum[-1] = 1.0
        random_values = self.rng.uniform(0.0, 1.0, size=self.num_particles)
        indexes = np.searchsorted(cumulative_sum, random_values, side="left")

        self.particles = self.particles[indexes]
        self.weights.fill(1.0 / self.num_particles)
