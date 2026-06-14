import numpy as np


class SpaceEnv:

    def __init__(self):

        self.start = np.array([0.0, 0.0], dtype=np.float32)
        self.goal = np.array([10.0, 10.0], dtype=np.float32)

        self.dt = 1.0
        self.damping = 0.98
        self.thrust_scale = 0.15
        self.max_velocity = 2.0
        self.sensor_fault_rate = 0.0
        self.sensor_noise_scale = 0.5
        self.process_rng = np.random.default_rng()
        self.sensor_rng = np.random.default_rng()

        self.reset()

    def seed(self, seed):

        self.process_rng = np.random.default_rng(
            seed
        )

        self.sensor_rng = np.random.default_rng(
            seed + 1
        )

    def reset(self):

        self.position = self.start.copy()
        self.velocity = np.zeros(2, dtype=np.float32)

        return self._get_state()

    def step(self, action):

        action = np.clip(action, -1.0, 1.0)

        # Convert action into acceleration/thrust
        acceleration = action * self.thrust_scale

        # adding da environmental uncertainty
        noise = (
            self.process_rng.standard_normal(2)
            .astype(np.float32)
            * 0.02
        )
        self.velocity += noise

        # Update velocity
        self.velocity += acceleration * self.dt

        # Damping
        self.velocity *= self.damping

        # Clamp velocity
        speed = np.linalg.norm(self.velocity)

        if speed > self.max_velocity:
            self.velocity = (
                self.velocity / speed * self.max_velocity
            )

        # Update position
        self.position += self.velocity * self.dt

        # Compute distance to goal
        distance = np.linalg.norm(
            self.goal - self.position
        )

        done = distance < 0.5

        reward = -distance

        return self._get_state(), reward, done

    def _get_state(self):

        state = np.concatenate([
            self.position,
            self.velocity,
            self.goal
        ])


        # SENSOR CORRUPTION
        if self.sensor_rng.random() < self.sensor_fault_rate:

            sensor_noise = (

                self.sensor_rng.standard_normal(
                    len(state)
                ).astype(np.float32)

                * self.sensor_noise_scale
            )

            state = state + sensor_noise

        return state
