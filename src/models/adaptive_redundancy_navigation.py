import copy
import torch
import torch.nn as nn


class AdaptiveRedundancyNavigation(nn.Module):

    def __init__(
        self,
        base_model,
        thrust_scale=0.15,
        damping=0.98,
        max_velocity=2.0,
        dt=1.0
    ):

        super().__init__()

        self.primary = copy.deepcopy(
            base_model
        )

        self.backup = copy.deepcopy(
            base_model
        )

        self.tmr_models = nn.ModuleList([
            copy.deepcopy(base_model),
            copy.deepcopy(base_model),
            copy.deepcopy(base_model)
        ])

        self.clean_checkpoint = {
            name: param.detach().clone()
            for name, param
            in base_model.state_dict().items()
        }

        self.thrust_scale = thrust_scale
        self.damping = damping
        self.max_velocity = max_velocity
        self.dt = dt

        self.previous_error = None
        self.suspicion = 0.0

        self.restore_count = 0
        self.fallback_count = 0
        self.backup_activation_count = 0
        self.tmr_activation_count = 0
        self.unsafe_action_count = 0

        self.neural_forward_count = 0
        self.control_step_count = 0

        self.single_mode_count = 0
        self.restore_mode_count = 0
        self.backup_mode_count = 0
        self.tmr_mode_count = 0
        self.fallback_mode_count = 0

        self.last_mode = "single"
        self.last_safety_score = 0.0
        self.last_predicted_progress = 0.0

        self.error_spike_threshold = 0.75
        self.suspicion_restore_threshold = 2.0
        self.suspicion_backup_threshold = 1.0
        self.suspicion_tmr_threshold = 3.0

        self.minimum_progress_threshold = -0.05
        self.bad_alignment_threshold = -0.25

    def restore_model(self, model):

        restored_state = {
            name: value.detach().clone()
            for name, value
            in self.clean_checkpoint.items()
        }

        model.load_state_dict(
            restored_state
        )

        self.restore_count += 1

    def restore_all(self):

        self.restore_model(
            self.primary
        )

        self.restore_model(
            self.backup
        )

        for model in self.tmr_models:

            self.restore_model(
                model
            )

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

    def run_model(self, model, state):

        self.neural_forward_count += 1

        return model(
            state
        )

    def tmr_vote(self, actions):

        stacked = torch.stack(
            actions
        )

        return torch.median(
            stacked,
            dim=0
        ).values

    def forward(self, state):

        self.control_step_count += 1

        # =========================
        # MODE 1: SINGLE MODEL
        # =========================

        primary_action = self.run_model(
            self.primary,
            state
        )

        primary_safety = self.evaluate_action(
            state,
            primary_action
        )

        self.last_safety_score = (
            primary_safety["safety_score"]
        )

        self.last_predicted_progress = (
            primary_safety["predicted_progress"]
        )

        if (
            not primary_safety["unsafe"]
            and self.suspicion < self.suspicion_backup_threshold
        ):

            self.last_mode = "single"
            self.single_mode_count += 1

            return primary_action

        self.unsafe_action_count += 1
        self.suspicion += 1.0

        # =========================
        # MODE 2: RESTORE PRIMARY
        # =========================

        self.restore_model(
            self.primary
        )

        restored_action = self.run_model(
            self.primary,
            state
        )

        restored_safety = self.evaluate_action(
            state,
            restored_action
        )

        if (
            not restored_safety["unsafe"]
            and self.suspicion < self.suspicion_backup_threshold
        ):

            self.last_mode = "restore"
            self.restore_mode_count += 1
            self.last_safety_score = (
                restored_safety["safety_score"]
            )
            self.last_predicted_progress = (
                restored_safety["predicted_progress"]
            )

            return restored_action

        # =========================
        # MODE 3: BACKUP BRANCH
        # =========================

        if self.suspicion < self.suspicion_tmr_threshold:

            self.backup_activation_count += 1

            backup_action = self.run_model(
                self.backup,
                state
            )

            backup_safety = self.evaluate_action(
                state,
                backup_action
            )

            candidates = []

            if not restored_safety["unsafe"]:

                candidates.append((
                    restored_action,
                    restored_safety
                ))

            if not backup_safety["unsafe"]:

                candidates.append((
                    backup_action,
                    backup_safety
                ))

            if len(candidates) > 0:

                best_action, best_safety = max(
                    candidates,
                    key=lambda item:
                        item[1]["safety_score"]
                )

                self.last_mode = "backup"
                self.backup_mode_count += 1
                self.last_safety_score = (
                    best_safety["safety_score"]
                )
                self.last_predicted_progress = (
                    best_safety["predicted_progress"]
                )

                return best_action

        # =========================
        # MODE 4: TMR ESCALATION
        # =========================

        self.tmr_activation_count += 1

        tmr_actions = [
            self.run_model(model, state)
            for model in self.tmr_models
        ]

        voted_action = self.tmr_vote(
            tmr_actions
        )

        voted_safety = self.evaluate_action(
            state,
            voted_action
        )

        if not voted_safety["unsafe"]:

            self.last_mode = "tmr"
            self.tmr_mode_count += 1
            self.last_safety_score = (
                voted_safety["safety_score"]
            )
            self.last_predicted_progress = (
                voted_safety["predicted_progress"]
            )

            return voted_action

        # =========================
        # MODE 5: FALLBACK
        # =========================

        self.restore_all()

        self.fallback_count += 1
        self.fallback_mode_count += 1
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

        self.suspicion = max(
            0.0,
            min(5.0, self.suspicion)
        )

        self.previous_error = error

    def get_compute_stats(self):

        if self.control_step_count == 0:

            avg_forwards = 0.0

        else:

            avg_forwards = (
                self.neural_forward_count
                / self.control_step_count
            )

        return {
            "neural_forward_count":
                self.neural_forward_count,

            "control_step_count":
                self.control_step_count,

            "avg_neural_forward_passes":
                avg_forwards,

            "single_mode_count":
                self.single_mode_count,

            "restore_mode_count":
                self.restore_mode_count,

            "backup_mode_count":
                self.backup_mode_count,

            "tmr_mode_count":
                self.tmr_mode_count,

            "fallback_mode_count":
                self.fallback_mode_count,

            "restore_count":
                self.restore_count,

            "fallback_count":
                self.fallback_count,

            "backup_activation_count":
                self.backup_activation_count,

            "tmr_activation_count":
                self.tmr_activation_count
        }