import numpy as np
import matplotlib.pyplot as plt

from physics_model import SpacecraftDynamics
from env.kalman_filter import KalmanFilter


def run_simulation(steps=200):

    # Initialize physics
    dynamics = SpacecraftDynamics(dt=1.0)

    # Initialize Kalman filter using same system matrices
    kf = KalmanFilter(
        A=dynamics.A,
        H=dynamics.H,
        Q=dynamics.process_noise_cov,
        R=dynamics.measurement_noise_cov
    )

    true_positions = []
    measured_positions = []
    estimated_positions = []

    for _ in range(steps):

        # True state propagation
        true_state = dynamics.step()

        # Noisy measurement
        measurement = dynamics.measure()

        # Kalman filter
        kf.predict()
        estimate = kf.update(measurement)

        true_positions.append(true_state[:2])
        measured_positions.append(measurement)
        estimated_positions.append(estimate[:2])

    return (
        np.array(true_positions),
        np.array(measured_positions),
        np.array(estimated_positions),
    )


def plot_results(true_pos, measured_pos, estimated_pos):

    plt.figure(figsize=(8, 6))

    plt.plot(true_pos[:, 0], true_pos[:, 1], label="True Trajectory")
    plt.scatter(measured_pos[:, 0], measured_pos[:, 1], 
                label="Measurements", s=10, alpha=0.5)
    plt.plot(estimated_pos[:, 0], estimated_pos[:, 1], 
             label="Kalman Estimate")

    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.title("Spacecraft Navigation: True vs Estimated Trajectory")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    true_pos, measured_pos, estimated_pos = run_simulation()
    plot_results(true_pos, measured_pos, estimated_pos)
