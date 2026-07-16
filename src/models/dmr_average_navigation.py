import torch
import torch.nn as nn
import copy


class DMRAverageNavigation(nn.Module):
    """
    Dual modular redundancy baseline.

    This model runs two independent copies of the base navigation model
    and returns the average of their actions.

    It does not use a comparator, meta-arbiter, safety scoring, reliability
    tracking, or recovery logic. This lets us test whether Hybrid's advantage
    comes from the meta-arbiter rather than simply having two models.
    """

    def __init__(self, base_model):
        super().__init__()

        self.model_a = copy.deepcopy(base_model)
        self.model_b = copy.deepcopy(base_model)

        self.total_calls = 0
        self.last_disagreement = 0.0

    def forward(self, state):
        action_a = self.model_a(state)
        action_b = self.model_b(state)

        disagreement = torch.norm(action_a - action_b)

        self.last_disagreement = disagreement.item()
        self.total_calls += 1

        return (action_a + action_b) / 2