import torch
import torch.nn as nn
import copy


class HybridNavigation(nn.Module):

    def __init__(
        self,
        base_model,
        disagreement_threshold=0.75,
        thrust_scale=0.15,
        damping=0.98,
        max_velocity=2.0,
        dt=1.0
    ):

        super().__init__()

        # =========================
        # REDUNDANT MODELS
        # =========================

        self.model_a = copy.deepcopy(
            base_model
        )

        self.model_b = copy.deepcopy(
            base_model
        )

        # =========================
        # DYNAMICS CONSTANTS
        # =========================

        self.thrust_scale = thrust_scale
        self.damping = damping
        self.max_velocity = max_velocity
        self.dt = dt

        # =========================
        # DISAGREEMENT THRESHOLD
        # =========================

        self.disagreement_threshold = (
            disagreement_threshold
        )

        # =========================
        # LOGGING
        # =========================

        self.last_disagreement = 0.0
        self.last_choice = "average"
        self.last_selected = "average"
        self.last_decision_reason = "initial"

        self.last_meta_score_a = 0.0
        self.last_meta_score_b = 0.0

        self.last_progress_a = 0.0
        self.last_progress_b = 0.0

        self.last_alignment_a = 0.0
        self.last_alignment_b = 0.0

        self.last_action_magnitude_a = 0.0
        self.last_action_magnitude_b = 0.0

        self.last_unsafe_a = False
        self.last_unsafe_b = False

        self.comparator_triggers = 0
        self.arbiter_triggers = 0
        self.total_calls = 0

        # =========================
        # TRUST METRICS
        # =========================

        self.reliability_a = 1.0
        self.reliability_b = 1.0

        self.suspicion_a = 0.0
        self.suspicion_b = 0.0

        self.previous_error = None

    def evaluate_action(
        self,
        state,
        action
    ):

        # State format:
        # [estimated_position_x,
        #  estimated_position_y,
        #  estimated_velocity_x,
        #  estimated_velocity_y,
        #  goal_x,
        #  goal_y]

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

        # This is intentionally mild.
        # We do not want the arbiter to panic under normal noise.
        if predicted_progress < -0.20:

            unsafe = True

        if alignment < -0.50:

            unsafe = True

        safety_score = (
            predicted_progress
            + 0.15 * alignment
            - 0.03 * action_magnitude
        )

        return {
            "unsafe":
                unsafe,

            "safety_score":
                safety_score.item(),

            "predicted_progress":
                predicted_progress.item(),

            "alignment":
                alignment.item(),

            "action_magnitude":
                action_magnitude.item()
        }

    def meta_score(
        self,
        safety,
        reliability,
        suspicion
    ):

        score = (
            safety["safety_score"]
            + 0.25 * reliability
            - 0.35 * suspicion
        )

        if safety["unsafe"]:

            score -= 1.0

        return score

    def forward(
        self,
        state
    ):

        # =========================
        # MODEL OUTPUTS
        # =========================

        action_a = self.model_a(
            state
        )

        action_b = self.model_b(
            state
        )

        self.total_calls += 1

        # =========================
        # DISAGREEMENT
        # =========================

        disagreement = torch.norm(
            action_a - action_b
        )

        self.last_disagreement = (
            disagreement.item()
        )

        # =========================
        # META-ARBITER SAFETY SCORING
        # =========================

        safety_a = self.evaluate_action(
            state,
            action_a
        )

        safety_b = self.evaluate_action(
            state,
            action_b
        )

        score_a = self.meta_score(
            safety_a,
            self.reliability_a,
            self.suspicion_a
        )

        score_b = self.meta_score(
            safety_b,
            self.reliability_b,
            self.suspicion_b
        )

        self.last_meta_score_a = score_a
        self.last_meta_score_b = score_b

        self.last_progress_a = (
            safety_a["predicted_progress"]
        )

        self.last_progress_b = (
            safety_b["predicted_progress"]
        )

        self.last_alignment_a = (
            safety_a["alignment"]
        )

        self.last_alignment_b = (
            safety_b["alignment"]
        )

        self.last_action_magnitude_a = (
            safety_a["action_magnitude"]
        )

        self.last_action_magnitude_b = (
            safety_b["action_magnitude"]
        )

        self.last_unsafe_a = (
            safety_a["unsafe"]
        )

        self.last_unsafe_b = (
            safety_b["unsafe"]
        )

        # =========================
        # CASE 1:
        # MODELS AGREE AND BOTH LOOK SAFE
        # =========================

        if (
            disagreement.item()
            < self.disagreement_threshold
            and not safety_a["unsafe"]
            and not safety_b["unsafe"]
        ):

            self.last_choice = "average"
            self.last_selected = "average"
            self.last_decision_reason = (
                "low_disagreement_safe_average"
            )

            return (
                action_a + action_b
            ) / 2

        # =========================
        # CASE 2:
        # DISAGREEMENT OR UNSAFE ACTION
        # =========================

        self.arbiter_triggers += 1

        if (
            disagreement.item()
            >= self.disagreement_threshold
        ):

            self.comparator_triggers += 1

        # =========================
        # META-ARBITER CHOOSES
        # =========================

        if score_a >= score_b:

            self.last_choice = "A"
            self.last_selected = "A"

            if safety_b["unsafe"] and not safety_a["unsafe"]:

                self.last_decision_reason = (
                    "B_unsafe_choose_A"
                )

            elif disagreement.item() >= self.disagreement_threshold:

                self.last_decision_reason = (
                    "high_disagreement_meta_choose_A"
                )

            else:

                self.last_decision_reason = (
                    "meta_choose_A"
                )

            return action_a

        else:

            self.last_choice = "B"
            self.last_selected = "B"

            if safety_a["unsafe"] and not safety_b["unsafe"]:

                self.last_decision_reason = (
                    "A_unsafe_choose_B"
                )

            elif disagreement.item() >= self.disagreement_threshold:

                self.last_decision_reason = (
                    "high_disagreement_meta_choose_B"
                )

            else:

                self.last_decision_reason = (
                    "meta_choose_B"
                )

            return action_b

    def update_outcome(
        self,
        error
    ):

        # =========================
        # FIRST STEP
        # =========================

        if self.previous_error is None:

            self.previous_error = error
            return

        # =========================
        # ERROR CHANGE
        # =========================

        improvement = (
            self.previous_error - error
        )

        # =========================
        # UPDATE TRUST
        # =========================

        if self.last_selected == "A":

            self.reliability_a += (
                0.03 * improvement
            )

            if improvement < -0.5:

                self.suspicion_a += 0.15

            else:

                self.suspicion_a *= 0.98

        elif self.last_selected == "B":

            self.reliability_b += (
                0.03 * improvement
            )

            if improvement < -0.5:

                self.suspicion_b += 0.15

            else:

                self.suspicion_b *= 0.98

        elif self.last_selected == "average":

            self.reliability_a += (
                0.015 * improvement
            )

            self.reliability_b += (
                0.015 * improvement
            )

            if improvement < -0.5:

                self.suspicion_a += 0.05
                self.suspicion_b += 0.05

            else:

                self.suspicion_a *= 0.99
                self.suspicion_b *= 0.99

        # =========================
        # GENERAL SUSPICION DECAY
        # =========================

        self.suspicion_a *= 0.995
        self.suspicion_b *= 0.995

        # =========================
        # CLAMP VALUES
        # =========================

        self.reliability_a = max(
            0.1,
            min(5.0, self.reliability_a)
        )

        self.reliability_b = max(
            0.1,
            min(5.0, self.reliability_b)
        )

        self.suspicion_a = max(
            0.0,
            min(5.0, self.suspicion_a)
        )

        self.suspicion_b = max(
            0.0,
            min(5.0, self.suspicion_b)
        )

        self.previous_error = error

    def get_stats(self):

        trigger_rate = 0.0

        if self.total_calls > 0:

            trigger_rate = (
                self.comparator_triggers
                / self.total_calls
            )

        arbiter_rate = 0.0

        if self.total_calls > 0:

            arbiter_rate = (
                self.arbiter_triggers
                / self.total_calls
            )

        return {
            "total_calls":
                self.total_calls,

            "comparator_triggers":
                self.comparator_triggers,

            "comparator_trigger_rate":
                trigger_rate,

            "arbiter_triggers":
                self.arbiter_triggers,

            "arbiter_trigger_rate":
                arbiter_rate,

            "reliability_a":
                self.reliability_a,

            "reliability_b":
                self.reliability_b,

            "suspicion_a":
                self.suspicion_a,

            "suspicion_b":
                self.suspicion_b
        }