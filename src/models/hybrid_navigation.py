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

        self.last_disagreement = 0.0
        self.last_choice = "average"

        self.comparator_triggers = 0
        self.total_calls = 0

        self.reliability_a = 1.0
        self.reliability_b = 1.0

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
        # GET ACTIONS
        # =========================

        action_a = self.model_a(state)

        action_b = self.model_b(state)

        # =========================
        # MEASURE DISAGREEMENT
        # =========================

        disagreement = torch.norm(
            action_a - action_b
        )

        self.last_disagreement = disagreement.item()

        self.total_calls += 1

        # =========================
        # SUPERVISOR MONITORING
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
        # RELIABILITY-WEIGHTED VOTING
        # =========================

        weight_a = max(
            self.reliability_a,
            0.1
        )

        weight_b = max(
            self.reliability_b,
            0.1
        )

        total_weight = (
            weight_a + weight_b
        )

        output = (

            weight_a * action_a

            +

            weight_b * action_b

        ) / total_weight

        # Logging only

        if weight_a >= weight_b:

            self.last_choice = "A"
            self.last_selected = "A"

        else:

            self.last_choice = "B"
            self.last_selected = "B"

        if disagreement >= self.disagreement_threshold:

            self.comparator_triggers += 1

        return output
        
        # =========================
        # CASE 2:
        # MODELS DISAGREE
        # =========================

        self.comparator_triggers += 1

        if self.reliability_a >= self.reliability_b:

            self.last_choice = "A"
            self.last_selected = "A"

            return action_a

        else:

            self.last_choice = "B"
            self.last_selected = "B"

            return action_b
        
    def update_outcome(self, error):

        if self.previous_error is None:

            self.previous_error = error
            return

        improvement = (
            self.previous_error - error
        )

        if self.last_selected == "A":

            self.reliability_a += (
                0.02 * improvement # Was 0.01 before
            )

        elif self.last_selected == "B":

            self.reliability_b += (
                0.02 * improvement # Was 0.01 before
            )

        self.reliability_a = max(
            0.1,
            min(5.0, self.reliability_a)
        )

        self.reliability_b = max(
            0.1,
            min(5.0, self.reliability_b)
        )

        self.previous_error = error