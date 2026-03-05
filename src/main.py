import torch
import copy
import numpy as np

from env.space_env import SpaceEnv
from radiation.radiation_env import inject_seu
from training.train_navigation import train_navigation
from meta.meta_agent import MetaAgent
from models.tmr_navigation import TMRNavigation
from visualize import plot

TRIALS = 100
STEPS = 60
SEVERITY = 0.02

env = SpaceEnv()

print("Training navigation model...")
base_model = train_navigation()

def run_condition(condition_name):

    errors = []

    for trial in range(TRIALS):

        seed = trial  # ensures identical radiation per trial

        env.reset()

        if condition_name == "control":
            model = copy.deepcopy(base_model)
            inject_seu(model, SEVERITY, seed=seed)

        elif condition_name == "tmr":
            tmr = TMRNavigation(base_model)
            for i, m in enumerate(tmr.models):
                inject_seu(m, SEVERITY, seed=seed + i + 1000)
            model = tmr

        elif condition_name == "meta":
            model = copy.deepcopy(base_model)
            inject_seu(model, SEVERITY, seed=seed)
            meta_agent = MetaAgent(base_model)

        total_error = 0

        state = torch.tensor(env.reset(), dtype=torch.float32)

        for step in range(STEPS):

            if condition_name == "tmr":
                action = model.forward(state)
            else:
                action = model(state)

            action = torch.tanh(action) * 0.5

            next_position = state[:2] + action
            goal = state[2:]

            error = torch.norm(goal - next_position)
            total_error += error.item()

            state = torch.cat([next_position.detach(), goal])

            # Meta repair logic
            if condition_name == "meta":
                if error.item() > 5.0:  # threshold
                    meta_agent.restore(model)

        errors.append(total_error)

    return np.mean(errors)


print("\nRunning 100-trial experiment...\n")

control_error = run_condition("control")
tmr_error = run_condition("tmr")
meta_error = run_condition("meta")

print("Average Cumulative Trajectory Error:")
print(f"Control: {control_error:.3f}")
print(f"TMR:     {tmr_error:.3f}")
print(f"Meta:    {meta_error:.3f}")


plot(base_model)