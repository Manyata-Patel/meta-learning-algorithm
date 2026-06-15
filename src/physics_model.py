import numpy as np

class SpacecraftDynamics:
    def __init__(self, dt=1.0):
        self.dt = dt
        
        # State: [x, y, vx, vy]
        self.state = np.zeros(4, dtype=np.float32)
        
        # System Matrices
        self.A = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float32)
        
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ], dtype=np.float32)
        
        # Covariances
        self.process_noise_cov = np.eye(4, dtype=np.float32) * 0.01
        self.measurement_noise_cov = np.eye(2, dtype=np.float32) * 0.1
        
        self.process_rng = np.random.default_rng()
        self.sensor_rng = np.random.default_rng()

    def step(self):
        # Propagate state: x_t = A * x_{t-1} + w
        noise = self.process_rng.multivariate_normal(
            np.zeros(4), self.process_noise_cov
        ).astype(np.float32)
        self.state = self.A @ self.state + noise
        return self.state

    def measure(self):
        # Measurement: z_t = H * x_t + v
        noise = self.sensor_rng.multivariate_normal(
            np.zeros(2), self.measurement_noise_cov
        ).astype(np.float32)
        measurement = self.H @ self.state + noise
        return measurement
