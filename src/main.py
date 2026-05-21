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
SEVERITY = 0.2 #0.1
RADIATION_RATE = 0.2 #0.1

env = SpaceEnv()

print("Training navigation model")

base_model = train_navigation()


def run_condition(condition_name):

    errors = []

    for trial in range(TRIALS):

        random.seed(trial)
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

        prev_error = None

        for _ in range(STEPS):

            # Inject SEU into model weights
            if random.random() < RADIATION_RATE:

                if condition_name == "control":
                    inject_seu(model, SEVERITY)

                elif condition_name == "tmr":
                    for m in model.models:
                        if random.random() < RADIATION_RATE:
                            inject_seu(m, SEVERITY)

                elif condition_name == "meta":
                    inject_seu(model, SEVERITY)

            action = model.forward(state) if condition_name == "tmr" else model(state)

            # Inject SEU directly into action (high-impact)
            if random.random() < RADIATION_RATE:
                action += torch.randn_like(action) * 0.05

            # IMPORTANT: don’t kill the noise - DELETED
            # action = torch.tanh(action)
            # action = action * 0.7

            next_state, reward, done = env.step(
            action.detach().numpy()
            )

            next_state_tensor = torch.tensor(
                next_state,
                dtype=torch.float32
            )

            position = next_state_tensor[:2]

            goal = next_state_tensor[4:]

            error = torch.norm(goal - position)

            state = next_state_tensor
            total_error += error.item()

            # Meta trigger (fixed)
            if condition_name == "meta" and prev_error is not None:
                if error.item() > prev_error * 1.5:
                    meta_agent.restore(model, alpha=0.05)

            prev_error = error.item()

            next_state, reward, done = env.step(
            action.detach().numpy()
            )

            next_state_tensor = torch.tensor(
            next_state,
            dtype=torch.float32
            )

            goal = next_state_tensor[4:]
            position = next_state_tensor[:2]

            error = torch.norm(goal - position)

            total_error += error.item()

            state = next_state_tensor

            if done:
                break
            # DELETED CODE:
            # state = torch.cat([next_position.detach(), goal])

            # if torch.norm(goal - next_position) < 0.5:
            #     break

        errors.append(total_error)

    return np.mean(errors)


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

    trajectory = [state[:2].detach().numpy()]  # include start
    prev_error = None

    for _ in range(STEPS):

        # Inject SEU into weights
        if random.random() < RADIATION_RATE:

            if condition_name == "control":
                inject_seu(model, SEVERITY)

            elif condition_name == "tmr":
                for m in model.models:
                    if random.random() < RADIATION_RATE:
                        inject_seu(m, SEVERITY)

            elif condition_name == "meta":
                inject_seu(model, SEVERITY)

        action = model.forward(state) if condition_name == "tmr" else model(state)

        # Inject SEU into action - TEMP COMMENT OUT
        # if random.random() < RADIATION_RATE:
        #     action += torch.randn_like(action) * 0.05

        action = torch.tanh(action)
        action = action * 0.7

        next_state, reward, done = env.step(
        action.detach().numpy()
        )

        next_state_tensor = torch.tensor(
            next_state,
            dtype=torch.float32
        )

        position = next_state_tensor[:2]

        goal = next_state_tensor[4:]

        error = torch.norm(goal - position)

        state = next_state_tensor

        trajectory.append(
        position.detach().numpy()
        )

        # Meta trigger (consistent with experiment)
        if condition_name == "meta" and prev_error is not None:
            if error.item() > prev_error * 1.5:
                meta_agent.restore(model, alpha = 0.05)

        prev_error = error.item()

        # DELETED CODE - state = torch.cat([next_position.detach(), goal])

        if done:
            break

    return np.array(trajectory), goal.detach().numpy()


# Generate trajectories
control_traj, goal = collect_trajectory("control")
tmr_traj, _ = collect_trajectory("tmr")
meta_traj, _ = collect_trajectory("meta")

plot(control_traj, tmr_traj, meta_traj, goal)


# Run experiment
print("\nRunning 100-trial experiment...\n")

control_error = run_condition("control")
tmr_error = run_condition("tmr")
meta_error = run_condition("meta")

print("Average Cumulative Trajectory Error:")
print("Control: " + control_error)
print("TMR: " + tmr_error)
print("Meta: " + meta_error)