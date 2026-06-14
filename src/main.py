import torch
import copy
import numpy as np
import random
import os
import pandas as pd

from datetime import datetime

from env.space_env import SpaceEnv
from radiation.advanced_radiation import (
    inject_fault,
    restore_transient_faults
)

from meta.anomaly_detector import (
    AnomalyDetector
)
from training.train_navigation import train_navigation
from meta.meta_agent import MetaAgent
from models.tmr_navigation import TMRNavigation
from models.hybrid_navigation import HybridNavigation
from visualize import plot, plot_bar_results
from models.navigation_model import NavigationNet


# =========================
# CONFIG
# =========================

TRIALS = 100 # WHEN TESTING - 20
STEPS = 60
RECOVERY_DEVIATION_THRESHOLD = 1.0

SEVERITY = 0.2
RADIATION_RATE = 0.2
FAULT_FRACTION = 0.001
FAULT_MODE = "persistent"
TARGET_LAYER = None
BURST_SIZE = 64

MODEL_PATH = "navigation_model.pth"

env = SpaceEnv()


# =========================
# LOAD / TRAIN MODEL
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

def radiation_active():

    return (
        SEVERITY > 0
        and RADIATION_RATE > 0
    )


def nominal_trajectory(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    nominal_env = SpaceEnv()
    nominal_env.seed(seed)
    nominal_env.sensor_fault_rate = 0.0
    nominal_env.sensor_noise_scale = 0.0

    model = copy.deepcopy(base_model)

    state = torch.tensor(
        nominal_env.reset(),
        dtype=torch.float32
    )

    positions = [
        state[:2].detach().numpy()
    ]

    for _ in range(STEPS):

        action = model(state)

        next_state, reward, done = nominal_env.step(
            action.detach().numpy()
        )

        state = torch.tensor(
            next_state,
            dtype=torch.float32
        )

        positions.append(
            state[:2].detach().numpy()
        )

        if done:

            break

    return positions


def reference_position(reference, index):

    if index < len(reference):

        return reference[index]

    return reference[-1]


def run_condition(condition_name):

    trajectory_deviations = []
    final_position_errors = []
    successes = []
    max_deviations = []
    recovery_latencies = []
    control_efforts = []
    timeline_logs = []
    detector = AnomalyDetector()

    for trial in range(TRIALS):

        seed = trial

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        reference = nominal_trajectory(seed)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        detector = AnomalyDetector()

        env.seed(seed)

        env.sensor_fault_rate = (
            RADIATION_RATE * 0.5
            if radiation_active()
            else 0.0
        )

        env.sensor_noise_scale = (
            SEVERITY * 0.25
            if radiation_active()
            else 0.0
        )

        # =========================
        # MODEL INIT
        # =========================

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

        total_trajectory_deviation = 0
        max_trajectory_deviation = 0
        total_control_effort = 0

        prev_error = None

        success = False
        active_fault_step = None
        trial_recovery_latencies = []
        final_position_error = None

        # =========================
        # MAIN LOOP
        # =========================

        for step in range(STEPS):

            # -------------------------
            # RADIATION INJECTION
            # -------------------------

            restore_data = None

            radiation_event = False

            if (
                radiation_active()
                and random.random() < RADIATION_RATE
            ):

                if condition_name == "control":

                    restore_data = inject_fault(

                        model,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        fault_fraction=FAULT_FRACTION,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

                    radiation_event = True

                elif condition_name == "tmr":

                    for m in model.models:

                        if random.random() < RADIATION_RATE:

                            inject_fault(

                                m,

                                mode=FAULT_MODE,

                                severity=SEVERITY,

                                fault_fraction=FAULT_FRACTION,

                                burst_size=BURST_SIZE,

                                target_layer=TARGET_LAYER
                            )

                            radiation_event = True

                elif condition_name == "meta":

                    restore_data = inject_fault(

                        model,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        fault_fraction=FAULT_FRACTION,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

                    radiation_event = True

                elif condition_name == "hybrid":

                    if random.random() < RADIATION_RATE:

                        inject_fault(

                            model.model_a,

                            mode=FAULT_MODE,

                            severity=SEVERITY,

                            fault_fraction=FAULT_FRACTION,

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

                        radiation_event = True

                    if random.random() < RADIATION_RATE:

                        inject_fault(

                            model.model_b,

                            mode=FAULT_MODE,

                            severity=SEVERITY,

                            fault_fraction=FAULT_FRACTION,

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

                        radiation_event = True

            # -------------------------
            # MODEL OUTPUT
            # -------------------------

            if condition_name in ["tmr", "hybrid"]:

                action = model.forward(state)

            else:

                action = model(state)

            # -------------------------
            # ACTUATOR CORRUPTION
            # -------------------------

            if (
                radiation_active()
                and random.random() < RADIATION_RATE
            ):

                action += (
                    torch.randn_like(action)
                    * SEVERITY
                    * 0.05
                )

                radiation_event = True

            total_control_effort += torch.norm(
                action
            ).item()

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

            reference_pos = reference_position(
                reference,
                step + 1
            )

            trajectory_deviation = np.linalg.norm(
                position.detach().numpy()
                - reference_pos
            )

            if condition_name == "hybrid":
                model.update_outcome(error.item())

            # =========================
            # ANOMALY DETECTION
            # =========================

            detector.update(error.item())

            if detector.is_anomalous():

                print(

                    f"[ANOMALY DETECTED] "

                    f"Trial {trial} "

                    f"Step {step}"
                )

                if condition_name == "meta":

                    meta_agent.corruption_level += 0.5

            total_trajectory_deviation += (
                trajectory_deviation
            )

            max_trajectory_deviation = max(
                max_trajectory_deviation,
                trajectory_deviation
            )

            if (
                radiation_event
                and active_fault_step is None
                and trajectory_deviation
                > RECOVERY_DEVIATION_THRESHOLD
            ):

                active_fault_step = step

            if (
                active_fault_step is not None
                and trajectory_deviation
                <= RECOVERY_DEVIATION_THRESHOLD
            ):

                trial_recovery_latencies.append(
                    step - active_fault_step
                )

                active_fault_step = None

            # =========================
            # TIMELINE LOGGING
            # =========================

            if condition_name == "meta":

                supervisor_data = meta_agent.supervise(
                    model,
                    error.item(),
                    radiation_severity=SEVERITY
                )

                confidence = supervisor_data[
                    "confidence"
                ]

                corruption_level = supervisor_data[
                    "corruption_level"
                ]

                rollback_count = supervisor_data[
                    "rollbacks"
                ]

                safe_mode = supervisor_data[
                    "safe_mode"
                ]

            else:

                confidence = 1.0

                corruption_level = 0.0

                rollback_count = 0

                safe_mode = False

            hybrid_disagreement = 0.0
            hybrid_choice = "none"
            hybrid_trigger_rate = 0.0

            if condition_name == "hybrid":

                hybrid_disagreement = (
                    model.last_disagreement
                )

                hybrid_choice = (
                    model.last_choice
                )

                if model.total_calls > 0:

                    hybrid_trigger_rate = (

                        model.comparator_triggers

                        / model.total_calls
                    )

            timeline_logs.append({

                "trial": trial,

                "step": step,

                "severity": SEVERITY,

                "condition": condition_name,

                "error": trajectory_deviation,

                "distance_to_goal": error.item(),

                "trajectory_deviation":
                    trajectory_deviation,

                "control_effort":
                    total_control_effort,

                "radiation_event":
                    radiation_event,

                "confidence": confidence,

                "corruption_level":
                    corruption_level,

                "rollback_count":
                    rollback_count,

                "safe_mode":
                    safe_mode,
                
                "hybrid_disagreement":
                    hybrid_disagreement,
                
                "hybrid_choice":
                    hybrid_choice,

                "hybrid_trigger_rate":
                    hybrid_trigger_rate,

                "reliability_a":
                    model.reliability_a
                    if condition_name == "hybrid"
                    else 0.0,
                "reliability_b":
                    model.reliability_b
                    if condition_name == "hybrid"
                    else 0.0,
                "suspicion_a":
                    model.suspicion_a
                    if condition_name == "hybrid"
                    else 0.0,
                "suspicion_b":
                    model.suspicion_b
                    if condition_name == "hybrid"
                    else 0.0
            })

            # =========================
            # RESTORE TRANSIENT ERRORS
            # =========================

            if (
                FAULT_MODE == "transient"
                and restore_data is not None
            ):

                restore_transient_faults(
                    restore_data
                )
                
            state = next_state_tensor

            final_position_error = error.item()

            if done:

                success = True
                break

        trajectory_deviations.append(
            total_trajectory_deviation / (step + 1)
        )

        final_position_errors.append(
            final_position_error
            if final_position_error is not None
            else float("nan")
        )

        successes.append(
            1 if success else 0
        )

        max_deviations.append(
            max_trajectory_deviation
        )

        recovery_latencies.extend(
            trial_recovery_latencies
        )

        control_efforts.append(
            total_control_effort
        )

    mean_trajectory_deviation = np.mean(
        trajectory_deviations
    )

    return {

        "mean_error": mean_trajectory_deviation,

        "mean_trajectory_deviation":
            mean_trajectory_deviation,

        "std_error": np.std(
            trajectory_deviations
        ),

        "mean_final_position_error": np.mean(
            final_position_errors
        ),

        "success_rate": np.mean(successes),

        "mean_max_deviation": np.mean(
            max_deviations),
        "mean_recovery_latency": (
            np.mean(recovery_latencies)
            if len(recovery_latencies) > 0
            else np.nan
        ),
        "mean_control_effort": np.mean(
            control_efforts
        ),
        "timeline_logs": timeline_logs,
        "restores": meta_agent.restore_count
        if condition_name == "meta"
        else 0,
        "rollbacks": meta_agent.rollback_count
        if condition_name == "meta"
        else 0
    }


# =========================
# COLLECT TRAJECTORY
# =========================

def collect_trajectory(condition_name):

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    env.seed(0)

    detector = AnomalyDetector()

    env.sensor_fault_rate = (
        RADIATION_RATE * 0.5
        if radiation_active()
        else 0.0
    )

    env.sensor_noise_scale = (
        SEVERITY * 0.25
        if radiation_active()
        else 0.0
    )

    # =========================
    # MODEL INIT
    # =========================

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

    # =========================
    # MAIN LOOP
    # =========================

    for step in range(STEPS):

        # -------------------------
        # RADIATION INJECTION
        # -------------------------

        restore_data = None

        if (
            radiation_active()
            and random.random() < RADIATION_RATE
        ):

            if condition_name == "control":

                restore_data = inject_fault(

                    model,

                    mode=FAULT_MODE,

                    severity=SEVERITY,

                    fault_fraction=FAULT_FRACTION,

                    burst_size=BURST_SIZE,

                    target_layer=TARGET_LAYER
                )

            elif condition_name == "tmr":

                for m in model.models:

                    if random.random() < RADIATION_RATE:

                        inject_fault(

                            m,

                            mode=FAULT_MODE,

                            severity=SEVERITY,

                            fault_fraction=FAULT_FRACTION,

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

            elif condition_name == "meta":

                restore_data = inject_fault(

                    model,

                    mode=FAULT_MODE,

                    severity=SEVERITY,

                    fault_fraction=FAULT_FRACTION,

                    burst_size=BURST_SIZE,

                    target_layer=TARGET_LAYER
                )

            elif condition_name == "hybrid":

                if random.random() < RADIATION_RATE:

                    inject_fault(

                        model.model_a,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        fault_fraction=FAULT_FRACTION,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

                if random.random() < RADIATION_RATE:

                    inject_fault(

                        model.model_b,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        fault_fraction=FAULT_FRACTION,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

        # -------------------------
        # MODEL OUTPUT
        # -------------------------

        if condition_name in ["tmr", "hybrid"]:

            action = model.forward(state)

        else:

            action = model(state)

        # -------------------------
        # ACTUATOR CORRUPTION
        # -------------------------

        if (
            radiation_active()
            and random.random() < RADIATION_RATE
        ):

            action += (

                torch.randn_like(action)

                * SEVERITY
                * 0.05
            )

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

        # =========================
        # ANOMALY DETECTION
        # =========================

        detector.update(error.item())

        if detector.is_anomalous():

            print(

                f"[ANOMALY DETECTED] "

                f"{condition_name} "

                f"Step {step}"
            )

            if condition_name == "meta":

                meta_agent.corruption_level += 0.5

        # =========================
        # TRAJECTORY
        # =========================

        trajectory.append(
            position.detach().numpy()
        )

        # =========================
        # META SUPERVISION
        # =========================

        if (
            condition_name == "meta"
            and prev_error is not None
        ):

            supervisor_stats = meta_agent.supervise(

                model,

                error.item(),

                radiation_severity=SEVERITY
            )

        prev_error = error.item()

        # =========================
        # RESTORE TRANSIENT ERRORS
        # =========================

        if (
            FAULT_MODE == "transient"
            and restore_data is not None
        ):

            restore_transient_faults(
                restore_data
            )

        state = next_state_tensor

        if done:

            break

    return np.array(trajectory), goal.detach().numpy()

# =========================
# SEVERITY SWEEP
# =========================

def run_severity_sweep():

    global SEVERITY

 
    severities = [
        0.0,
        0.05,
        0.1,
        0.2,
        0.4,
        0.8,
        1.2,
        2.0
    ]
    # TEMPORARY for testing purposes:
    # severities = [
    #     2.0
    # ]
    # =========================
    # LOG DIRECTORY SETUP
    # =========================

    logs_dir = "logs"

    os.makedirs(
        logs_dir,
        exist_ok=True
    )

    # =========================
    # AUTO NUMBER EXPERIMENTS
    # =========================

    existing_experiments = []

    for name in os.listdir(logs_dir):

        if name.startswith("experiment_"):

            try:

                number = int(
                    name.split("_")[1]
                )

                existing_experiments.append(
                    number
                )

            except:

                pass

    if len(existing_experiments) == 0:

        experiment_number = 1

    else:

        experiment_number = (
            max(existing_experiments) + 1
        )

    # =========================
    # CREATE EXPERIMENT FOLDER
    # =========================

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    experiment_dir = (

        f"{logs_dir}/"
        f"experiment_{experiment_number}_"
        f"{timestamp}"
    )

    os.makedirs(
        experiment_dir,
        exist_ok=True
    )

    print("\n==============================")
    print(
        f"Experiment #{experiment_number}"
    )
    print("==============================")

    all_results = []
    all_timeline_logs = []

    for severity in severities:

        SEVERITY = severity

        print("\n==============================")
        print(f"SEVERITY = {severity}")
        print("==============================")

        control_results = run_condition("control")
        tmr_results = run_condition("tmr")
        meta_results = run_condition("meta")
        hybrid_results = run_condition("hybrid")
        all_timeline_logs.extend(
            control_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            tmr_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            meta_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            hybrid_results["timeline_logs"]
        )

        conditions = {

            "control": control_results,
            "tmr": tmr_results,
            "meta": meta_results,
            "hybrid": hybrid_results
        }

        for condition_name, results in conditions.items():

            all_results.append({

                "severity": severity,
                "condition": condition_name,

                "mean_error":
                    results["mean_error"],

                "mean_trajectory_deviation":
                    results["mean_trajectory_deviation"],

                "std_error":
                    results["std_error"],

                "mean_final_position_error":
                    results["mean_final_position_error"],

                "success_rate":
                    results["success_rate"],

                "mean_max_deviation":
                    results["mean_max_deviation"],

                "mean_recovery_latency":
                    results["mean_recovery_latency"],

                "mean_control_effort":
                    results["mean_control_effort"],

                "restores":
                    results["restores"],

                "rollbacks":
                    results["rollbacks"]
            })

        plot_bar_results(

            control_results,
            tmr_results,
            meta_results,
            hybrid_results,

            save_path=
                f"{experiment_dir}/bar_severity_{severity}.png"
        )

        control_traj, goal = collect_trajectory("control")
        tmr_traj, _ = collect_trajectory("tmr")
        meta_traj, _ = collect_trajectory("meta")
        hybrid_traj, _ = collect_trajectory("hybrid")

        plot(

            control_traj,
            tmr_traj,
            meta_traj,
            hybrid_traj,
            goal,

            save_path=
                f"{experiment_dir}/trajectory_severity_{severity}.png"
        )

    # =========================
    # SAVE CSV
    # =========================

    df = pd.DataFrame(all_results)

    csv_path = (
        f"{experiment_dir}/results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    timeline_df = pd.DataFrame(
    all_timeline_logs
    )

    timeline_df.to_csv(

        f"{experiment_dir}/timeline.csv",

        index=False
    )

    # =========================
    # SAVE SUMMARY
    # =========================

    with open(

        f"{experiment_dir}/summary.txt",
        "w"

    ) as f:

        f.write(
            "SEU Navigation Experiment Summary\n\n"
        )

        f.write(
            f"Trials: {TRIALS}\n"
        )

        f.write(
            f"Steps: {STEPS}\n"
        )

        f.write(
            f"Radiation Rate: {RADIATION_RATE}\n\n"
        )

        f.write(
            f"Fault Fraction: {FAULT_FRACTION}\n\n"
        )

        for severity in severities:

            f.write(
                f"\n=== Severity {severity} ===\n"
            )

            subset = df[
                df["severity"] == severity
            ]

            f.write(
                subset.to_string(index=False)
            )

            f.write("\n\n")

    print("\n==============================")
    print("EXPERIMENT COMPLETE")
    print("==============================")

    print(
        f"Saved to: {experiment_dir}"
    )


# =========================
# MAIN
# =========================

if __name__ == "__main__":

    print(
        "\nRunning experiment...\n"
    )

    run_severity_sweep()
