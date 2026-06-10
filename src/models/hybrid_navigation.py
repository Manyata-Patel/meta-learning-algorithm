import torch
import torch.nn as nn
import copy

from meta.meta_agent import MetaAgent


class HybridNavigation(nn.Module):

    def __init__(self, base_model):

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
        # LOGGING
        # =========================

        self.last_disagreement = 0.0
        self.last_choice = "average"

        self.comparator_triggers = 0
        self.total_calls = 0

        # =========================
        # TRUST METRICS
        # =========================

        self.reliability_a = 1.0
        self.reliability_b = 1.0

        self.suspicion_a = 0.0
        self.suspicion_b = 0.0

        self.previous_error = None
        self.last_selected = None

        # =========================
        # META SUPERVISORS
        # =========================

        self.meta_a = MetaAgent(
            self.model_a
        )

        self.meta_b = MetaAgent(
            self.model_b
        )

        # =========================
        # DISAGREEMENT THRESHOLD
        # =========================

        self.disagreement_threshold = 1.0

    def forward(self, state):

        # =========================
        # MODEL OUTPUTS
        # =========================

        action_a = self.model_a(state)

        action_b = self.model_b(state)

        # =========================
        # DISAGREEMENT
        # =========================

        disagreement = torch.norm(
            action_a - action_b
        )

        self.last_disagreement = (
            disagreement.item()
        )

        self.total_calls += 1

        # =========================
        # META MONITORING
        # =========================

        self.meta_a.supervise(
            self.model_a,
            disagreement.item()
        )

        self.meta_b.supervise(
            self.model_b,
            disagreement.item()
        )

        # =========================
        # CASE 1:
        # MODELS AGREE
        # =========================

        if disagreement < self.disagreement_threshold:

            self.last_choice = "average"
            self.last_selected = "average"

            return (
                action_a + action_b
            ) / 2

        # =========================
        # CASE 2:
        # MODELS DISAGREE
        # =========================

        self.comparator_triggers += 1

        score_a = (
            self.reliability_a
            - self.suspicion_a
        )

        score_b = (
            self.reliability_b
            - self.suspicion_b
        )

        if score_a >= score_b:

            self.last_choice = "A"
            self.last_selected = "A"

            return action_a

        else:

            self.last_choice = "B"
            self.last_selected = "B"

            return action_b

    def update_outcome(self, error):

        # =========================
        # FIRST STEP
        # =========================

        if self.previous_error is None:

            self.previous_error = error
            return

        # =========================
        # IMPROVEMENT
        # =========================

        improvement = (
            self.previous_error - error
        )

        # =========================
        # UPDATE RELIABILITY
        # =========================

        if self.last_selected == "A":

            self.reliability_a += (
                0.02 * improvement
            )

            if improvement < -0.5:

                self.suspicion_a += 0.1

        elif self.last_selected == "B":

            self.reliability_b += (
                0.02 * improvement
            )

            if improvement < -0.5:

                self.suspicion_b += 0.1

        # =========================
        # DECAY SUSPICION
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