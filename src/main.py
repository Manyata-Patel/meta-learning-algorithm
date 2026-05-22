import torch
import copy
import numpy as np
import random
import os

from env.space_env import SpaceEnv
from radiation.radiation_env import inject_seu
from training.train_navigation import train_navigation
from meta.meta_agent import MetaAgent
from models.tmr_navigation import TMRNavigation
from visualize import plot, plot_bar_results
from models.navigation_model import NavigationNet


TRIALS = 100
STEPS = 60
SEVERITY = 0.2 #0.1
RADIATION_RATE = 0.2 #0.1

env = SpaceEnv()

# No longer retraining every run, so no need for this statement - print("Training navigation model")

MODEL_PATH = "navigation_model.pth"

# base_model = train_navigation()

if os.path.exists(MODEL_PATH):

    print("Loading saved navigation model...")

    base_model = NavigationNet()

    base_model.load_state_dict(
        torch.load(MODEL_PATH)
    )

else:

    print("Training new navigation model...")

    base_model = train_navigation()

    torch.save(
        base_model.state_dict(),
        MODEL_PATH
    )

def run_severity_sweep():

    severities = [
        0.05,
        0.1,
        0.2,
        0.4,
        0.8,
        1.2,
        2.0
    ]

    for severity in severities:

        global SEVERITY
        SEVERITY = severity

        print(f"\n==============================")
        print(f"SEVERITY = {severity}")
        print(f"==============================")

        control_results = run_condition("control")
        tmr_results = run_condition("tmr")
        meta_results = run_condition("meta")

        print("\nCONTROL")
        print(control_results)

        print("\nTMR")
        print(tmr_results)

        print("\nMETA")
        print(meta_results)

def run_condition(condition_name):

    errors = []
    successes = []
    max_deviations = []

    for trial in range(TRIALS):

        random.seed(trial)
        np.random.seed(trial)
        torch.manual_seed(trial)

        env.reset()

        if condition_name == "control":

            model = copy.deepcopy(base_model)

        elif condition_name == "tmr":

            model = TMRNavigation(base_model)

        elif condition_name == "meta":

            model = copy.deepcopy(base_model)
            meta_agent = MetaAgent(base_model)

        state = torch.tensor(
            env.reset(),
            dtype=torch.float32
        )

        total_error = 0
        max_error = 0

        prev_error = None

        success = False

        for step in range(STEPS):

            # Radiation fault injection
            if random.random() < RADIATION_RATE:

                if condition_name == "control":

                    inject_seu(
                        model,
                        SEVERITY
                    )

                elif condition_name == "tmr":

                    for m in model.models:

                        if random.random() < RADIATION_RATE:

                            inject_seu(
                                m,
                                SEVERITY
                            )

                elif condition_name == "meta":

                    inject_seu(
                        model,
                        SEVERITY
                    )

            # Controller output
            action = (
                model.forward(state)
                if condition_name == "tmr"
                else model(state)
            )

            # Optional actuator corruption
            if random.random() < RADIATION_RATE:

                action += (
                    torch.randn_like(action)
                    * 0.05
                )

            # Environment step
            next_state, reward, done = env.step(
                action.detach().numpy()
            )

            next_state_tensor = torch.tensor(
                next_state,
                dtype=torch.float32
            )

            position = next_state_tensor[:2]
            goal = next_state_tensor[4:]

            error = torch.norm(
                goal - position
            )

            total_error += error.item()

            max_error = max(
                max_error,
                error.item()
            )

            # Meta repair trigger
            if (
                condition_name == "meta"
                and prev_error is not None
            ):

                if error.item() > prev_error * 1.5:

                    meta_agent.restore(
                        model,
                        alpha=0.05
                    )

            prev_error = error.item()

            state = next_state_tensor

            if done:

                success = True
                break

        errors.append(total_error)

        successes.append(
            1 if success else 0
        )

        max_deviations.append(max_error)

    return {
        "mean_error": np.mean(errors),
        "std_error": np.std(errors),
        "success_rate": np.mean(successes),
        "mean_max_deviation": np.mean(max_deviations)
    }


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

run_severity_sweep()

