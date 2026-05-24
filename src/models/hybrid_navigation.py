import torch
import torch.nn as nn
import copy

from meta.meta_agent import MetaAgent


class HybridNavigation(nn.Module):

    def __init__(self, base_model):

        super().__init__()

        # -------------------------
        # TWO REDUNDANT MODELS
        # -------------------------

        self.model_a = copy.deepcopy(base_model)

        self.model_b = copy.deepcopy(base_model)

        # -------------------------
        # META REPAIR AGENTS
        # -------------------------

        self.meta_a = MetaAgent(
            self.model_a
        )

        self.meta_b = MetaAgent(
            self.model_b
        )

        # -------------------------
        # DISAGREEMENT THRESHOLD
        # -------------------------

        self.disagreement_threshold = 1.0   #0.5

    def forward(self, state):

        # -------------------------
        # GET ACTIONS
        # -------------------------

        action_a = self.model_a(state)

        action_b = self.model_b(state)

        # -------------------------
        # MEASURE DISAGREEMENT
        # -------------------------

        disagreement = torch.norm(
            action_a - action_b
        )

        # =========================
        # CASE 1:
        # BOTH MODELS AGREE
        # =========================

        if disagreement < self.disagreement_threshold:

            return (
                action_a + action_b
            ) / 2

        # =========================
        # CASE 2:
        # MODELS DISAGREE
        # =========================

        norm_a = torch.norm(action_a)

        norm_b = torch.norm(action_b)

        # -------------------------
        # PICK MORE STABLE OUTPUT
        # -------------------------

        if norm_a < norm_b:

            # repair model B

            self.meta_b.restore(
                self.model_b,
                disagreement.item()
            )

            return action_a

        else:

            # repair model A

            self.meta_a.restore(
                self.model_a,
                disagreement.item()
            )

            return action_b