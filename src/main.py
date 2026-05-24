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
from models.hybrid_navigation import HybridNavigation
from visualize import plot, plot_bar_results
from models.navigation_model import NavigationNet


TRIALS = 100
STEPS = 60

SEVERITY = 0.2
RADIATION_RATE = 0.2

env = SpaceEnv()

MODEL_PATH = "navigation_model.pth"


# =========================
# LOAD OR TRAIN BASE MODEL
# =========================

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


# =========================
# RUN SINGLE CONDITION
# =========================

def run_condition(condition_name):

    errors = []
    successes = []
    max_deviations = []

    for trial in range(TRIALS):

        random.seed(trial)
        np.random.seed(trial)
        torch.manual_seed(trial)

        env.reset()

        # -------------------------
        # MODEL INITIALIZATION
        # -------------------------

        if condition_name == "control":

            model = copy.deepcopy(base_model)

        elif condition_name == "tmr":

            model = TMRNavigation(base_model)

        elif condition_name == "meta":

            model = copy.deepcopy(base_model)

            meta_agent = MetaAgent(base_model)

        elif condition_name == "hybrid":

            model = HybridNavigation(base_model)

        else:

            raise ValueError(
                f"Unknown condition: {condition_name}"
            )

        state = torch.tensor(
            env.reset(),
            dtype=torch.float32
        )

        total_error = 0
        max_error = 0

        prev_error = None

        success = False

        # -------------------------
        # MAIN SIMULATION LOOP
        # -------------------------

        for step in range(STEPS):

            # -------------------------
            # RADIATION FAULT INJECTION
            # -------------------------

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

                elif condition_name == "hybrid":

                    if random.random() < RADIATION_RATE:

                        inject_seu(
                            model.model_a,
                            SEVERITY
                        )

                    if random.random() < RADIATION_RATE:

                        inject_seu(
                            model.model_b,
                            SEVERITY
                        )

            # -------------------------
            # MODEL OUTPUT
            # -------------------------

            if condition_name in ["tmr", "hybrid"]:

                action = model.forward(state)

            else:

                action = model(state)

            # -------------------------
            # OPTIONAL ACTUATOR CORRUPTION
            # -------------------------

            if random.random() < RADIATION_RATE:

                action += (
                    torch.randn_like(action)
                    * 0.05
                )

            # -------------------------
            # ENVIRONMENT STEP
            # -------------------------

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

            # -------------------------
            # META REPAIR
            # -------------------------

            if (
                condition_name == "meta"
                and prev_error is not None
            ):

                severity_score = (
                    error.item() - prev_error
                )

                if severity_score > 2.0:

                    meta_agent.restore(
                        model,
                        severity_score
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

        "mean_max_deviation": np.mean(
            max_deviations
        )
    }


# =========================
# TRAJECTORY COLLECTION
# =========================

def collect_trajectory(condition_name):

    random.seed(0)

    env.reset()

    # -------------------------
    # MODEL INITIALIZATION
    # -------------------------

    if condition_name == "control":

        model = copy.deepcopy(base_model)

    elif condition_name == "tmr":

        model = TMRNavigation(base_model)

    elif condition_name == "meta":

        model = copy.deepcopy(base_model)

        meta_agent = MetaAgent(base_model)

    elif condition_name == "hybrid":

        model = HybridNavigation(base_model)

    else:

        raise ValueError(
            f"Unknown condition: {condition_name}"
        )

    state = torch.tensor(
        env.reset(),
        dtype=torch.float32
    )

    trajectory = [
        state[:2].detach().numpy()
    ]

    prev_error = None

    # -------------------------
    # SIMULATION LOOP
    # -------------------------

    for _ in range(STEPS):

        # -------------------------
        # FAULT INJECTION
        # -------------------------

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

            elif condition_name == "hybrid":

                if random.random() < RADIATION_RATE:

                    inject_seu(
                        model.model_a,
                        SEVERITY
                    )

                if random.random() < RADIATION_RATE:

                    inject_seu(
                        model.model_b,
                        SEVERITY
                    )

        # -------------------------
        # MODEL ACTION
        # -------------------------

        if condition_name in ["tmr", "hybrid"]:

            action = model.forward(state)

        else:

            action = model(state)

        action = torch.tanh(action)

        action = action * 0.7

        # -------------------------
        # ENVIRONMENT STEP
        # -------------------------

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

        trajectory.append(
            position.detach().numpy()
        )

        # -------------------------
        # META REPAIR
        # -------------------------

        if (
            condition_name == "meta"
            and prev_error is not None
        ):

            severity_score = (
                error.item() - prev_error
            )

            if severity_score > 2.0:

                meta_agent.restore(
                    model,
                    severity_score
                )

        prev_error = error.item()

        state = next_state_tensor

        if done:

            break

    return np.array(trajectory), goal.detach().numpy()


# =========================
# SEVERITY SWEEP
# =========================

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

        print("\n==============================")
        print(f"SEVERITY = {severity}")
        print("==============================")

        control_results = run_condition(
            "control"
        )

        tmr_results = run_condition(
            "tmr"
        )

        meta_results = run_condition(
            "meta"
        )

        hybrid_results = run_condition(
            "hybrid"
        )

        print("\nCONTROL")
        print(control_results)

        print("\nTMR")
        print(tmr_results)

        print("\nMETA")
        print(meta_results)

        print("\nHYBRID")
        print(hybrid_results)

        plot_bar_results(
            control_results,
            tmr_results,
            meta_results,
            hybrid_results
        )


# =========================
# TRAJECTORY VISUALIZATION
# =========================

control_traj, goal = collect_trajectory(
    "control"
)

tmr_traj, _ = collect_trajectory(
    "tmr"
)

meta_traj, _ = collect_trajectory(
    "meta"
)

hybrid_traj, _ = collect_trajectory(
    "hybrid"
)

plot(
    control_traj,
    tmr_traj,
    meta_traj,
    hybrid_traj,
    goal
)


# =========================
# RUN EXPERIMENT
# =========================

print(
    "\nRunning 100-trial experiment...\n"
)

run_severity_sweep()