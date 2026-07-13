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
# from meta.meta_agent import MetaAgent
from models.tmr_navigation import TMRNavigation
from models.hybrid_navigation import HybridNavigation
from models.dmr_average_navigation import DMRAverageNavigation
from visualize import plot, plot_bar_results
from models.navigation_model import NavigationNet


# =========================
# CONFIG
# =========================

# TRIALS = 100
# STEPS = 60

# RADIATION_RATE = 0.02
# FAULT_MODE = "sparse_transient"
# SEED_OFFSET = 30000

TRIALS = 100 # WHEN TESTING - 20
STEPS = 60

SEVERITY = 0.2
RADIATION_RATE = 0.02
SEED_OFFSET = 30000
FAULT_MODE = "sparse_transient" # transient 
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

def get_effective_radiation_rate():

    if SEVERITY <= 0.0:

        return 0.0

    return RADIATION_RATE


def generate_reference_trajectory(seed):

    """
    Generates a seed-matched no-radiation reference trajectory.

    This keeps normal process noise and baseline sensor noise,
    but removes radiation-induced faults, dropouts, actuator corruption,
    and weight corruption.

    This lets trajectory deviation measure the effect of radiation,
    not random seed differences.
    """

    reference_env = SpaceEnv()

    reference_env.seed(seed)

    reference_env.sensor_fault_rate = 0.0
    reference_env.measurement_dropout_rate = 0.0

    # Keep realistic baseline sensor noise.
    reference_env.sensor_noise_scale = 0.1

    reference_model = copy.deepcopy(base_model)
    reference_model.eval()

    state_np = reference_env.reset()

    trajectory = [
        reference_env.position.copy()
    ]

    for step in range(STEPS):

        state = torch.tensor(
            state_np,
            dtype=torch.float32
        )

        with torch.no_grad():

            action = reference_model(state)

        state_np, reward, done = reference_env.step(
            action.detach().numpy()
        )

        trajectory.append(
            reference_env.position.copy()
        )

        if done:

            break

    return np.array(trajectory)

# =========================
# RUN SINGLE CONDITION
# =========================

def run_condition(condition_name):

    errors = []
    successes = []
    max_deviations = []
    trajectory_deviations = []

    neural_forward_counts = []
    control_step_counts = []
    avg_forward_passes = []

    trial_records = []
    timeline_logs = []
    hybrid_comparator_rates = []
    hybrid_arbiter_rates = []

    for trial in range(TRIALS):

       # seed = trial + int(SEVERITY * 1000)
        seed = trial + int(SEVERITY * 1000) + SEED_OFFSET

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env.seed(seed)

        effective_radiation_rate = get_effective_radiation_rate()

        detector = AnomalyDetector()

        env.sensor_fault_rate = (
            effective_radiation_rate * 0.3
        )

        env.measurement_dropout_rate = (
            effective_radiation_rate * 0.1
        )

        env.sensor_noise_scale = (
            0.1 + SEVERITY * 0.2
        )

        env.reset()

        # =========================
        # MODEL INIT
        # =========================

        if condition_name == "control":

            model = copy.deepcopy(base_model)

        elif condition_name == "tmr":

            model = TMRNavigation(base_model)

        # elif condition_name == "meta":

        #     model = copy.deepcopy(base_model)

        #     meta_agent = MetaAgent(base_model)

        elif condition_name == "dmr_average":
            model = DMRAverageNavigation(base_model)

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
            env.position.copy()
        ]

        total_error = 0
        max_error = 0

        prev_error = None

        success = False

        # trajectory = [
        #     env.position.copy()
        # ]

        # =========================
        # MAIN LOOP
        # =========================

        for step in range(STEPS):

            # -------------------------
            # RADIATION INJECTION
            # -------------------------

            # -------------------------
            # RADIATION INJECTION
            # -------------------------

            # Fault model:
            # Each neural model copy is independently exposed to the same
            # per-step probability of weight corruption.
            #
            # This makes the fault model easier to describe:
            # - control has 1 exposed model copy
            # - dmr_average has 2 exposed model copies
            # - hybrid has 2 exposed model copies
            # - tmr has 3 exposed model copies
            #
            # Therefore, TMR has more redundancy but also more neural copies
            # exposed to possible faults.

            restore_data = []

            if condition_name == "control":

                if random.random() < effective_radiation_rate:

                    restore_data.extend(
                        inject_fault(
                            model,
                            mode=FAULT_MODE,
                            severity=SEVERITY,
                            burst_size=BURST_SIZE,
                            target_layer=TARGET_LAYER
                        )
                    )

            elif condition_name == "tmr":

                for m in model.models:

                    if random.random() < effective_radiation_rate:

                        restore_data.extend(
                            inject_fault(
                                m,
                                mode=FAULT_MODE,
                                severity=SEVERITY,
                                burst_size=BURST_SIZE,
                                target_layer=TARGET_LAYER
                            )
                        )

            elif condition_name == "dmr_average":

                if random.random() < effective_radiation_rate:

                    restore_data.extend(
                        inject_fault(
                            model.model_a,
                            mode=FAULT_MODE,
                            severity=SEVERITY,
                            burst_size=BURST_SIZE,
                            target_layer=TARGET_LAYER
                        )
                    )

                if random.random() < effective_radiation_rate:

                    restore_data.extend(
                        inject_fault(
                            model.model_b,
                            mode=FAULT_MODE,
                            severity=SEVERITY,
                            burst_size=BURST_SIZE,
                            target_layer=TARGET_LAYER
                        )
                    )

            elif condition_name == "hybrid":

                if random.random() < effective_radiation_rate:

                    restore_data.extend(
                        inject_fault(
                            model.model_a,
                            mode=FAULT_MODE,
                            severity=SEVERITY,
                            burst_size=BURST_SIZE,
                            target_layer=TARGET_LAYER
                        )
                    )

                if random.random() < effective_radiation_rate:

                    restore_data.extend(
                        inject_fault(
                            model.model_b,
                            mode=FAULT_MODE,
                            severity=SEVERITY,
                            burst_size=BURST_SIZE,
                            target_layer=TARGET_LAYER
                        )
                    )

            # -------------------------
            # MODEL OUTPUT
            # -------------------------

            if condition_name in ["tmr", "dmr_average", "hybrid"]:

                action = model.forward(state)

            else:

                action = model(state)


            if condition_name == "control":

                neural_forward_this_step = 1

            elif condition_name == "tmr":

                neural_forward_this_step = 3
            
            elif condition_name in ["dmr_average", "hybrid"]:
                neural_forward_this_step = 2

            else:

                neural_forward_this_step = 0

            # -------------------------
            # ACTUATOR CORRUPTION
            # -------------------------

            if random.random() < effective_radiation_rate:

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

            trajectory.append(env.position.copy())

            goal = next_state_tensor[4:]

            error = torch.norm(
                goal - position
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

            total_error += error.item()

            max_error = max(
                max_error,
                error.item()
            )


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

                "neural_forward_this_step":
                    neural_forward_this_step,

                "expected_forward_passes":
                    neural_forward_this_step,

                "error": error.item(),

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
                    else 0.0,
                "hybrid_meta_score_a":
                    model.last_meta_score_a
                    if condition_name == "hybrid"
                    else 0.0,

                "hybrid_meta_score_b":
                    model.last_meta_score_b
                    if condition_name == "hybrid"
                    else 0.0,

                "hybrid_decision_reason":
                    model.last_decision_reason
                    if condition_name == "hybrid"
                    else "none",

                "hybrid_progress_a":
                    model.last_progress_a
                    if condition_name == "hybrid"
                    else 0.0,

                "hybrid_progress_b":
                    model.last_progress_b
                    if condition_name == "hybrid"
                    else 0.0,

                "hybrid_alignment_a":
                    model.last_alignment_a
                    if condition_name == "hybrid"
                    else 0.0,

                "hybrid_alignment_b":
                    model.last_alignment_b
                    if condition_name == "hybrid"
                    else 0.0,

                "hybrid_unsafe_a":
                    model.last_unsafe_a
                    if condition_name == "hybrid"
                    else False,

                "hybrid_unsafe_b":
                    model.last_unsafe_b
                    if condition_name == "hybrid"
                    else False,

                "hybrid_arbiter_trigger_rate":
                    (
                        model.arbiter_triggers / model.total_calls
                        if condition_name == "hybrid"
                        and model.total_calls > 0
                        else 0.0
                    )
            })

            # =========================
            # RESTORE TRANSIENT ERRORS
            # =========================

            if (FAULT_MODE == "transient"
                and len(restore_data) > 0):

                restore_transient_faults(
                    restore_data
                )
                
            state = next_state_tensor

            if done:

                success = True
                break

        reference_traj = generate_reference_trajectory(
            seed
        )

        traj = np.array(
            trajectory
        )

        N = min(
            len(traj),
            len(reference_traj)
        )

        deviation = np.mean(
            np.linalg.norm(
                traj[:N] - reference_traj[:N],
                axis=1
            )
        )

        trajectory_deviations.append(
            deviation
        )

        if condition_name == "hybrid":

            hybrid_stats = model.get_stats()

            hybrid_comparator_rates.append(
                hybrid_stats["comparator_trigger_rate"]
            )

            hybrid_arbiter_rates.append(
                hybrid_stats["arbiter_trigger_rate"]
            )

        else:

            hybrid_comparator_rates.append(0.0)
            hybrid_arbiter_rates.append(0.0)


        steps_completed = step + 1

        if condition_name == "control":

            forwards = steps_completed * 1

        elif condition_name == "tmr":

            forwards = steps_completed * 3

        elif condition_name in ["dmr_average", "hybrid"]:

            forwards = steps_completed * 2

        else:

            forwards = 0

        neural_forward_counts.append(
            forwards
        )

        control_step_counts.append(
            steps_completed
        )

        avg_forward_passes.append(
            forwards / steps_completed
        )

        trial_records.append({
            "severity": SEVERITY,
            "condition": condition_name,
            "trial": trial,
            "seed": seed,
            "total_error": total_error,
            "max_error": max_error,
            "success": 1 if success else 0,
            "trajectory_deviation": deviation,
            "steps_completed": steps_completed,
            "neural_forward_count": forwards,
            "avg_neural_forward_passes": forwards / steps_completed
        })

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
            max_deviations),
        "mean_trajectory_deviation": np.mean(trajectory_deviations),
        "timeline_logs": timeline_logs,
        "mean_hybrid_comparator_trigger_rate":
            np.mean(hybrid_comparator_rates),
        "mean_neural_forward_count":
            np.mean(neural_forward_counts),

        "mean_control_steps":
            np.mean(control_step_counts),

        "avg_neural_forward_passes":
            np.mean(avg_forward_passes),
        "mean_hybrid_arbiter_trigger_rate":
            np.mean(hybrid_arbiter_rates),
        "p90_error": 
            np.percentile(errors, 90),
        "p95_error": 
            np.percentile(errors, 95),
        "trial_records": trial_records

        # "restores": meta_agent.restore_count
        # if condition_name == "meta"
        # else 0,
        # "rollbacks": meta_agent.rollback_count
        # if condition_name == "meta"
        # else 0
    }


# =========================
# COLLECT TRAJECTORY
# =========================

def collect_trajectory(condition_name):

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    env.seed(0)

    env.sensor_fault_rate = (
        RADIATION_RATE * 0.3
    )

    env.measurement_dropout_rate = (
        RADIATION_RATE * 0.1
    )

    env.sensor_noise_scale = (
        0.1 + SEVERITY * 0.2
    )

    env.reset()

    detector = AnomalyDetector()

    env.sensor_fault_rate = RADIATION_RATE * 0.5

    env.sensor_noise_scale = SEVERITY * 0.25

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
        env.position.copy()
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

        if random.random() < RADIATION_RATE:

            if condition_name == "control":

                restore_data = inject_fault(

                    model,

                    mode=FAULT_MODE,

                    severity=SEVERITY,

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

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

            elif condition_name == "meta":

                restore_data = inject_fault(

                    model,

                    mode=FAULT_MODE,

                    severity=SEVERITY,

                    burst_size=BURST_SIZE,

                    target_layer=TARGET_LAYER
                )

            elif condition_name == "hybrid":

                if random.random() < RADIATION_RATE:

                    inject_fault(

                        model.model_a,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

                if random.random() < RADIATION_RATE:

                    inject_fault(

                        model.model_b,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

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

        if random.random() < RADIATION_RATE:

            action += (

                torch.randn_like(action)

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
            env.position.copy()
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
    global RADIATION_RATE

    # severities = [
    #     0.0,
    #     0.05,
    #     0.1,
    #     0.2,
    #     0.4,
    #     0.8,
    #     1.2,
    #     2.0
    # ]


    # TEMPORARY 
    severities = [
        0.01,
        0.05,
        0.1,
        0.2,
        0.4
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
    all_trial_records = []

    # # Generate ideal trajectory with no radiation
    # old_severity = SEVERITY
    # SEVERITY = 0.0

    # ideal_traj, _ = collect_trajectory("control")

    # SEVERITY = old_severity

    # =========================
    # IDEAL NO-RADIATION TRAJECTORY
    # =========================

    # old_severity = SEVERITY
    # old_radiation_rate = RADIATION_RATE

    # SEVERITY = 0.0
    # RADIATION_RATE = 0.0

    # ideal_traj, _ = collect_trajectory(
    #     "control"
    # )

    # SEVERITY = old_severity
    # RADIATION_RATE = old_radiation_rate

    for severity in severities:

        SEVERITY = severity

        print("\n==============================")
        print(f"SEVERITY = {severity}")
        print("==============================")

        control_results = run_condition(
            "control",
            #ideal_traj
        )

        tmr_results = run_condition(
            "tmr",
           # ideal_traj
        )

        # meta_results = run_condition(
        #     "meta",
        #    # ideal_traj
        # )

        dmr_average_results = run_condition("dmr_average")

        hybrid_results = run_condition(
            "hybrid",
           # ideal_traj
        )
    
        all_timeline_logs.extend(
            control_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            tmr_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            dmr_average_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            hybrid_results["timeline_logs"]
        )


        all_trial_records.extend(
            control_results["trial_records"]
        )

        all_trial_records.extend(
            tmr_results["trial_records"]
        )

        all_trial_records.extend(
            dmr_average_results["trial_records"]
        )

        all_trial_records.extend(
            hybrid_results["trial_records"]
        )

        conditions = {

            "control": control_results,
            "tmr": tmr_results,
            # "meta": meta_results,
            "dmr_average": dmr_average_results,
            "hybrid": hybrid_results
        }

        for condition_name, results in conditions.items():

            all_results.append({

                "severity": severity,
                "condition": condition_name,

                "mean_error":
                    results["mean_error"],

                "std_error":
                    results["std_error"],

                "success_rate":
                    results["success_rate"],

                "mean_max_deviation":
                    results["mean_max_deviation"],

                "mean_trajectory_deviation":
                    results["mean_trajectory_deviation"],

                "mean_neural_forward_count":
                    results["mean_neural_forward_count"],

                "mean_control_steps":
                    results["mean_control_steps"],

                "avg_neural_forward_passes":
                    results["avg_neural_forward_passes"],

                "success_per_forward":
                    (
                        results["success_rate"]
                        / results["avg_neural_forward_passes"]
                        if results["avg_neural_forward_passes"] > 0
                        else 0.0
                    ),

                "mean_hybrid_comparator_trigger_rate":
                    results["mean_hybrid_comparator_trigger_rate"],

                "mean_hybrid_arbiter_trigger_rate":
                    results["mean_hybrid_arbiter_trigger_rate"],
                
                "p90_error":
                    results["p90_error"],
                
                "p95_error":
                    results["p95_error"],
            })

        """
        TEMPORARILY commenting out bar graph plotting
        """
        # plot_bar_results(

        #     control_results,
        #     tmr_results,
        #     meta_results,
        #     hybrid_results,

        #     save_path=
        #         f"{experiment_dir}/bar_severity_{severity}.png"
        # )

        # control_traj, goal = collect_trajectory("control")
        # tmr_traj, _ = collect_trajectory("tmr")
        # meta_traj, _ = collect_trajectory("meta")
        # hybrid_traj, _ = collect_trajectory("hybrid")

        # plot(

        #     control_traj,
        #     tmr_traj,
        #     meta_traj,
        #     hybrid_traj,
        #     goal,

        #     save_path=
        #         f"{experiment_dir}/trajectory_severity_{severity}.png"
        # )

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

    trial_df = pd.DataFrame(
    all_trial_records
    )

    trial_df.to_csv(
        f"{experiment_dir}/trial_results.csv",
        index=False
    )

    compact_columns = [
        "severity",
        "condition",
        "mean_error",
        "p90_error",
        "p95_error",
        "success_rate",
        "mean_trajectory_deviation",
        "avg_neural_forward_passes",
        "success_per_forward",
        "mean_hybrid_comparator_trigger_rate",
        "mean_hybrid_arbiter_trigger_rate",
    ]

    compact_df = df[compact_columns].copy()

    compact_df.to_csv(
        f"{experiment_dir}/results_compact.csv",
        index=False
    )

    with open(f"{experiment_dir}/results_compact_pretty.txt", "w") as f:

        f.write(
            compact_df.to_string(index=False)
        )


    print("\nKey comparison: TMR vs DMR Average vs Hybrid")
    print("===========================================")

    comparison_df = df[
        df["condition"].isin(["tmr", "dmr_average", "hybrid"])
    ][
        [
            "severity",
            "condition",
            "mean_error",
            "p90_error",
            "p95_error",
            "success_rate",
            "mean_trajectory_deviation",
            "avg_neural_forward_passes",
            "success_per_forward"
        ]
    ]

    print(
        comparison_df.to_string(index=False)
    )


    
    # =========================
    # MONTE CARLO SUMMARY
    # =========================

    monte_carlo_summary = []

    for severity in severities:

        tmr_subset = trial_df[
            (trial_df["severity"] == severity)
            & (trial_df["condition"] == "tmr")
        ]

        hybrid_subset = trial_df[
            (trial_df["severity"] == severity)
            & (trial_df["condition"] == "hybrid")
        ]

        monte_carlo_summary.append({
            "severity": severity,

            "tmr_mean_error":
                tmr_subset["total_error"].mean(),

            "hybrid_mean_error":
                hybrid_subset["total_error"].mean(),

            "mean_error_difference_tmr_minus_hybrid":
                tmr_subset["total_error"].mean()
                - hybrid_subset["total_error"].mean(),

            "tmr_success_rate":
                tmr_subset["success"].mean(),

            "hybrid_success_rate":
                hybrid_subset["success"].mean(),

            "success_difference_hybrid_minus_tmr":
                hybrid_subset["success"].mean()
                - tmr_subset["success"].mean(),

            "tmr_mean_trajectory_deviation":
                tmr_subset["trajectory_deviation"].mean(),

            "hybrid_mean_trajectory_deviation":
                hybrid_subset["trajectory_deviation"].mean(),

            "trajectory_difference_tmr_minus_hybrid":
                tmr_subset["trajectory_deviation"].mean()
                - hybrid_subset["trajectory_deviation"].mean(),

            "tmr_mean_forward_passes":
                tmr_subset["avg_neural_forward_passes"].mean(),

            "hybrid_mean_forward_passes":
                hybrid_subset["avg_neural_forward_passes"].mean()
        })

    monte_carlo_df = pd.DataFrame(
        monte_carlo_summary
    )

    monte_carlo_df.to_csv(
        f"{experiment_dir}/monte_carlo_summary.csv",
        index=False
    )

    with open(f"{experiment_dir}/monte_carlo_summary_pretty.txt", "w") as f:

        f.write(
            monte_carlo_df.to_string(index=False)
        )


    # =========================
    # ABLATION SUMMARY
    # =========================

    ablation_summary = []

    for severity in severities:

        tmr_subset = trial_df[
            (trial_df["severity"] == severity)
            & (trial_df["condition"] == "tmr")
        ]

        dmr_subset = trial_df[
            (trial_df["severity"] == severity)
            & (trial_df["condition"] == "dmr_average")
        ]

        hybrid_subset = trial_df[
            (trial_df["severity"] == severity)
            & (trial_df["condition"] == "hybrid")
        ]

        ablation_summary.append({
            "severity": severity,

            "tmr_mean_error":
                tmr_subset["total_error"].mean(),

            "dmr_average_mean_error":
                dmr_subset["total_error"].mean(),

            "hybrid_mean_error":
                hybrid_subset["total_error"].mean(),

            "hybrid_minus_dmr_error":
                hybrid_subset["total_error"].mean()
                - dmr_subset["total_error"].mean(),

            "hybrid_minus_tmr_error":
                hybrid_subset["total_error"].mean()
                - tmr_subset["total_error"].mean(),

            "tmr_success_rate":
                tmr_subset["success"].mean(),

            "dmr_average_success_rate":
                dmr_subset["success"].mean(),

            "hybrid_success_rate":
                hybrid_subset["success"].mean(),

            "hybrid_minus_dmr_success":
                hybrid_subset["success"].mean()
                - dmr_subset["success"].mean(),

            "hybrid_minus_tmr_success":
                hybrid_subset["success"].mean()
                - tmr_subset["success"].mean(),

            "tmr_trajectory_deviation":
                tmr_subset["trajectory_deviation"].mean(),

            "dmr_average_trajectory_deviation":
                dmr_subset["trajectory_deviation"].mean(),

            "hybrid_trajectory_deviation":
                hybrid_subset["trajectory_deviation"].mean(),

            "hybrid_minus_dmr_trajectory":
                hybrid_subset["trajectory_deviation"].mean()
                - dmr_subset["trajectory_deviation"].mean(),

            "hybrid_minus_tmr_trajectory":
                hybrid_subset["trajectory_deviation"].mean()
                - tmr_subset["trajectory_deviation"].mean()
        })

    # Ablation metrics
    ablation_df = pd.DataFrame(
        ablation_summary
    )

    ablation_df.to_csv(
        f"{experiment_dir}/ablation_summary.csv",
        index=False
    )

    with open(f"{experiment_dir}/ablation_summary_pretty.txt", "w") as f:

        f.write(
            ablation_df.to_string(index=False)
        )

    # Monte Carlo trial metrics
    print("\nMonte Carlo Summary: TMR vs Hybrid")
    print("==================================")

    print(
        monte_carlo_df.to_string(index=False)
    )


    print("\nAblation Summary")
    print("================")

    print(
        ablation_df.to_string(index=False)
    )


    # =========================
    # SAVE SUMMARY
    # =========================

    summary_path = f"{experiment_dir}/summary.txt"

    with open(summary_path, "w") as f:

        f.write("SEU Navigation Experiment Summary\n")
        f.write("=================================\n\n")

        f.write(f"Trials: {TRIALS}\n")
        f.write(f"Steps: {STEPS}\n")
        f.write(f"Radiation Rate: {RADIATION_RATE}\n")
        f.write(f"Seed Offset: {SEED_OFFSET}\n")
        f.write(f"Experiment Directory: {experiment_dir}\n\n")

        f.write("Conditions:\n")
        f.write("- control: single neural navigation model\n")
        f.write("- tmr: triple modular redundancy, 3 neural passes per step\n")
        f.write("- dmr_average: dual model redundancy with simple output averaging, 2 neural passes per step\n")
        f.write("- hybrid: meta-arbitrated dual neural redundancy, 2 neural passes per step\n\n")

        for severity in severities:

            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write(f"Severity {severity}\n")
            f.write("=" * 80 + "\n\n")

            subset = df[
                df["severity"] == severity
            ].copy()

            for _, row in subset.iterrows():

                f.write(f"Condition: {row['condition']}\n")

                f.write("-" * 40 + "\n")

                f.write(
                    f"Mean Error:                  {row['mean_error']:.4f}\n"
                )

                f.write(
                    f"P90 Error:                   {row['p90_error']:.4f}\n"
                )

                f.write(
                    f"P95 Error:                   {row['p95_error']:.4f}\n"
                )

                f.write(
                    f"Std Error:                   {row['std_error']:.4f}\n"
                )

                f.write(
                    f"Success Rate:                {row['success_rate']:.4f}\n"
                )

                f.write(
                    f"Mean Max Deviation:          {row['mean_max_deviation']:.4f}\n"
                )

                f.write(
                    f"Mean Trajectory Deviation:   {row['mean_trajectory_deviation']:.4f}\n"
                )

                f.write(
                    f"Mean Neural Forward Count:   {row['mean_neural_forward_count']:.4f}\n"
                )

                f.write(
                    f"Mean Control Steps:          {row['mean_control_steps']:.4f}\n"
                )

                f.write(
                    f"Avg Neural Forward Passes:   {row['avg_neural_forward_passes']:.4f}\n"
                )

                f.write(
                    f"Success per Forward:         {row['success_per_forward']:.4f}\n"
                )

                f.write(
                    f"Hybrid Comparator Rate:      {row['mean_hybrid_comparator_trigger_rate']:.4f}\n"
                )

                f.write(
                    f"Hybrid Arbiter Rate:         {row['mean_hybrid_arbiter_trigger_rate']:.4f}\n"
                )

                f.write("\n")

    print("\n==============================")
    print("EXPERIMENT COMPLETE")
    print("==============================")

    print(
        f"Saved to: {experiment_dir}")


# =========================
# MAIN
# =========================

print(
    "\nRunning experiment...\n"
)

run_severity_sweep()