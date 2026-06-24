import copy
import torch
import torch.nn as nn


class CheckpointNavigation(nn.Module):

    def __init__(
        self,
        base_model,
        thrust_scale=0.15,
        damping=0.98,
        max_velocity=2.0,
        dt=1.0
    ):

        super().__init__()

        self.model = copy.deepcopy(
            base_model
        )

        self.clean_checkpoint = {
            name: param.detach().clone()
            for name, param
            in self.model.state_dict().items()
        }

        self.thrust_scale = thrust_scale
        self.damping = damping
        self.max_velocity = max_velocity
        self.dt = dt

        self.previous_error = None
        self.suspicion = 0.0

        self.restore_count = 0
        self.fallback_count = 0
        self.unsafe_action_count = 0

        self.last_mode = "model"
        self.last_safety_score = 0.0
        self.last_predicted_progress = 0.0

        self.error_spike_threshold = 0.75
        self.suspicion_restore_threshold = 2.0

        self.minimum_progress_threshold = -0.05
        self.bad_alignment_threshold = -0.25

    def restore_model(self):

        restored_state = {
            name: value.detach().clone()
            for name, value
            in self.clean_checkpoint.items()
        }

        self.model.load_state_dict(
            restored_state
        )

        self.restore_count += 1
        self.suspicion = 0.0

    def fallback_action(self, state):

        position = state[:2]
        velocity = state[2:4]
        goal = state[4:]

        to_goal = goal - position

        distance = torch.norm(
            to_goal
        )

        direction = (
            to_goal
            / (distance + 1e-6)
        )

        action = (
            direction
            - 0.5 * velocity
        )

        if distance < 2.0:

            action = action * (
                distance / 2.0
            )

        action = torch.clamp(
            action,
            -1.0,
            1.0
        )

        return action

    def evaluate_action(self, state, action):

        position = state[:2]
        velocity = state[2:4]
        goal = state[4:]

        action = torch.clamp(
            action,
            -1.0,
            1.0
        )

        current_distance = torch.norm(
            goal - position
        )

        predicted_velocity = (
            velocity
            + action * self.thrust_scale * self.dt
        )

        predicted_velocity = (
            predicted_velocity
            * self.damping
        )

        speed = torch.norm(
            predicted_velocity
        )

        if speed > self.max_velocity:

            predicted_velocity = (
                predicted_velocity
                / (speed + 1e-6)
                * self.max_velocity
            )

        predicted_position = (
            position
            + predicted_velocity * self.dt
        )

        predicted_distance = torch.norm(
            goal - predicted_position
        )

        predicted_progress = (
            current_distance
            - predicted_distance
        )

        to_goal = goal - position

        goal_direction = (
            to_goal
            / (torch.norm(to_goal) + 1e-6)
        )

        action_direction = (
            action
            / (torch.norm(action) + 1e-6)
        )

        alignment = torch.dot(
            goal_direction,
            action_direction
        )

        action_magnitude = torch.norm(
            action
        )

        unsafe = False

        if not torch.isfinite(action).all():

            unsafe = True

        if predicted_progress < self.minimum_progress_threshold:

            unsafe = True

        if alignment < self.bad_alignment_threshold:

            unsafe = True

        safety_score = (
            predicted_progress
            + 0.1 * alignment
            - 0.02 * action_magnitude
        )

        return {
            "unsafe": unsafe,
            "safety_score": safety_score.item(),
            "predicted_progress": predicted_progress.item(),
            "alignment": alignment.item(),
            "action_magnitude": action_magnitude.item()
        }

    def forward(self, state):

        raw_action = self.model(
            state
        )

        safety = self.evaluate_action(
            state,
            raw_action
        )

        self.last_safety_score = (
            safety["safety_score"]
        )

        self.last_predicted_progress = (
            safety["predicted_progress"]
        )

        if not safety["unsafe"]:

            self.last_mode = "model"

            return raw_action

        self.unsafe_action_count += 1

        self.suspicion += 1.0

        self.restore_model()

        restored_action = self.model(
            state
        )

        restored_safety = self.evaluate_action(
            state,
            restored_action
        )

        self.last_safety_score = (
            restored_safety["safety_score"]
        )

        self.last_predicted_progress = (
            restored_safety["predicted_progress"]
        )

        if not restored_safety["unsafe"]:

            self.last_mode = "restored_model"

            return restored_action

        self.fallback_count += 1
        self.last_mode = "fallback"

        return self.fallback_action(
            state
        )

    def update_outcome(self, error):

        if self.previous_error is None:

            self.previous_error = error
            return

        delta_error = (
            error - self.previous_error
        )

        if delta_error > self.error_spike_threshold:

            self.suspicion += min(
                3.0,
                delta_error
            )

        else:

            self.suspicion *= 0.95

        if self.suspicion >= self.suspicion_restore_threshold:

            self.restore_model()

        self.previous_error = error