import torch
import copy
import numpy as np
import random

from env.space_env import SpaceEnv
from radiation.radiation_env import inject_seu
from training.train_navigation import train_navigation
from meta.meta_agent import MetaAgent
from models.tmr_navigation import TMRNavigation
from visualize import plot

TRIALS = 100
STEPS = 60
SEVERITY = 0.02
RADIATION_RATE = 0.03  # probability of SEU per step

env = SpaceEnv()

print("Training navigation model")
base_model = train_navigation()


def run_condition(condition_name):

    errors = []

    for trial in range(TRIALS):

        seed = trial
        random.seed(seed)

        env.reset()

        if condition_name == "control":
            model = copy.deepcopy(base_model)

        elif condition_name == "tmr":
            model = TMRNavigation(base_model)

        elif condition_name == "meta":
            model = copy.deepcopy(base_model)
            meta_agent = MetaAgent(base_model)

        total_error = 0
        state = torch.tensor(env.reset(), dtype=torch.float32)

        for _ in range(STEPS):

            # Inject radiation DURING flight
            if random.random() < RADIATION_RATE:

                if condition_name == "control":
                    inject_seu(model, SEVERITY)

                elif condition_name == "tmr":
                    for m in model.models:
                        inject_seu(m, SEVERITY)

                elif condition_name == "meta":
                    inject_seu(model, SEVERITY)

            action = model.forward(state) if condition_name == "tmr" else model(state)
            action = torch.tanh(action) * 0.5

            next_position = state[:2] + action
            goal = state[2:]

            error = torch.norm(goal - next_position)
            total_error += error.item()

            state = torch.cat([next_position.detach(), goal])

            # Meta agent repair trigger
            if condition_name == "meta" and error.item() > 5.0:
                meta_agent.restore(model)

            # Stop if goal reached
            if torch.norm(goal - next_position) < 0.5:
                break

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


# Visualization

def collect_trajectory(condition_name):

    random.seed(0)
    env.reset()

    if condition_name == "control":
        model = copy.deepcopy(base_model)

    elif condition_name == "tmr":
        model = TMRNavigation(base_model)

    elif condition_name == "meta":
        model = copy.deepcopy(base_model)
        meta_agent = MetaAgent(base_model)

    state = torch.tensor(env.reset(), dtype=torch.float32)
    trajectory = []

    for _ in range(STEPS):

        # Radiation event
        if random.random() < RADIATION_RATE:

            if condition_name == "control":
                inject_seu(model, SEVERITY)

            elif condition_name == "tmr":
                for m in model.models:
                    inject_seu(m, SEVERITY)

            elif condition_name == "meta":
                inject_seu(model, SEVERITY)

        action = model.forward(state) if condition_name == "tmr" else model(state)
        action = torch.tanh(action) * 0.5

        next_position = state[:2] + action
        goal = state[2:]

        error = torch.norm(goal - next_position)

        trajectory.append(next_position.detach().numpy())

        state = torch.cat([next_position.detach(), goal])

        if condition_name == "meta" and error.item() > 5.0:
            meta_agent.restore(model)

        if torch.norm(goal - next_position) < 0.5:
            break

    return np.array(trajectory), goal.detach().numpy()


control_traj, goal = collect_trajectory("control")
tmr_traj, _ = collect_trajectory("tmr")
meta_traj, _ = collect_trajectory("meta")

plot(
    control_traj,
    tmr_traj,
    meta_traj,
    goal
)