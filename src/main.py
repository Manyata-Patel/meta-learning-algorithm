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
from models.checkpoint_navigation import CheckpointNavigation
from visualize import plot, plot_bar_results
from models.navigation_model import NavigationNet
from models.adaptive_redundancy_navigation import AdaptiveRedundancyNavigation


# =========================
# CONFIG
# =========================

TRIALS = 100 # WHEN TESTING - 20
STEPS = 60

SEVERITY = 0.2
RADIATION_RATE = 0.2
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

    single_mode_counts = []
    restore_mode_counts = []
    backup_mode_counts = []
    tmr_mode_counts = []
    fallback_mode_counts = []
    timeline_logs = []
    detector = AnomalyDetector()

    for trial in range(TRIALS):

        seed = trial + int(SEVERITY * 1000)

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

        elif condition_name == "checkpoint":
            model = CheckpointNavigation(base_model)

        elif condition_name == "tmr":

            model = TMRNavigation(base_model)

        elif condition_name == "meta":

            model = copy.deepcopy(base_model)

            meta_agent = MetaAgent(base_model)

        elif condition_name == "hybrid":

            model = HybridNavigation(base_model)
            
        elif condition_name == "adaptive":

            model = AdaptiveRedundancyNavigation(base_model)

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

            restore_data = None

            if random.random() < effective_radiation_rate:

                if condition_name == "control":

                    restore_data = inject_fault(

                        model,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

                elif condition_name == "checkpoint":

                    restore_data = inject_fault(
                        model.model,
                        mode = FAULT_MODE,
                        severity = SEVERITY, 
                        burst_size = BURST_SIZE, 
                        target_layer = TARGET_LAYER
                    )

                elif condition_name == "tmr":

                    for m in model.models:

                        if random.random() < effective_radiation_rate:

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

                    if random.random() < effective_radiation_rate:

                        inject_fault(

                            model.model_a,

                            mode=FAULT_MODE,

                            severity=SEVERITY,

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

                    if random.random() < effective_radiation_rate:

                        inject_fault(

                            model.model_b,

                            mode=FAULT_MODE,

                            severity=SEVERITY,

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

                elif condition_name == "adaptive":

                    restore_data = inject_fault(

                        model.primary,

                        mode=FAULT_MODE,

                        severity=SEVERITY,

                        burst_size=BURST_SIZE,

                        target_layer=TARGET_LAYER
                    )

                    if random.random() < effective_radiation_rate:

                        inject_fault(

                            model.backup,

                            mode=FAULT_MODE,

                            severity=SEVERITY,

                            burst_size=BURST_SIZE,

                            target_layer=TARGET_LAYER
                        )

                    for tmr_model in model.tmr_models:

                        if random.random() < effective_radiation_rate:

                            inject_fault(

                                tmr_model,

                                mode=FAULT_MODE,

                                severity=SEVERITY,

                                burst_size=BURST_SIZE,

                                target_layer=TARGET_LAYER
                            )


            # -------------------------
            # MODEL OUTPUT
            # -------------------------
            forward_count_before = (
                model.neural_forward_count
                if condition_name == "adaptive"
                else 0
            )

            if condition_name in [
                "tmr",
                "hybrid",
                "adaptive"
            ]:

                action = model.forward(
                    state
                )

            else:

                action = model(
                    state
                )


            if condition_name == "adaptive":

                forward_count_after = (
                    model.neural_forward_count
                )

                neural_forward_this_step = (
                    forward_count_after
                    - forward_count_before
                )

            elif condition_name == "control":

                neural_forward_this_step = 1

            elif condition_name == "checkpoint":

                neural_forward_this_step = 1

            elif condition_name == "tmr":

                neural_forward_this_step = 3

            elif condition_name == "hybrid":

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

            if condition_name == "checkpoint":
                model.update_outcome(error.item())

            if condition_name == "adaptive":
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
            
            adaptive_stats = {}

            if condition_name == "adaptive":

                adaptive_stats = model.get_compute_stats()

                step_neural_forwards = (
                    neural_forward_this_step
                )

                avg_neural_forwards_so_far = (
                    adaptive_stats[
                        "avg_neural_forward_passes"
                    ]
                )

            else:

                step_neural_forwards = (
                    neural_forward_this_step
                )

                avg_neural_forwards_so_far = (
                    neural_forward_this_step
                )

            timeline_logs.append({

                "trial": trial,

                "step": step,

                "severity": SEVERITY,

                "condition": condition_name,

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

                "checkpoint_restores":
                    model.restore_count
                    if condition_name == "checkpoint"
                    else 0,

                "checkpoint_fallbacks":
                    model.fallback_count
                    if condition_name == "checkpoint"
                    else 0,

                "checkpoint_unsafe_actions":
                    model.unsafe_action_count
                    if condition_name == "checkpoint"
                    else 0,

                "checkpoint_suspicion":
                    model.suspicion
                    if condition_name == "checkpoint"
                    else 0.0,

                "checkpoint_mode":
                    model.last_mode
                    if condition_name == "checkpoint"
                    else "none",

                "checkpoint_safety_score":
                    model.last_safety_score
                    if condition_name == "checkpoint"
                    else 0.0,

                "checkpoint_predicted_progress":
                    model.last_predicted_progress
                    if condition_name == "checkpoint"
                    else 0.0,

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

                "neural_forward_this_step":
                    step_neural_forwards,

                "avg_neural_forwards_so_far":
                    avg_neural_forwards_so_far,

                "adaptive_mode":
                    model.last_mode
                    if condition_name == "adaptive"
                    else "none",

                "adaptive_suspicion":
                    model.suspicion
                    if condition_name == "adaptive"
                    else 0.0,

                "adaptive_restore_count":
                    model.restore_count
                    if condition_name == "adaptive"
                    else 0,

                "adaptive_fallback_count":
                    model.fallback_count
                    if condition_name == "adaptive"
                    else 0,

                "adaptive_backup_activations":
                    model.backup_activation_count
                    if condition_name == "adaptive"
                    else 0,

                "adaptive_tmr_activations":
                    model.tmr_activation_count
                    if condition_name == "adaptive"
                    else 0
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

        if condition_name == "adaptive":

            compute_stats = model.get_compute_stats()

            neural_forward_counts.append(
                compute_stats["neural_forward_count"]
            )

            control_step_counts.append(
                compute_stats["control_step_count"]
            )

            avg_forward_passes.append(
                compute_stats["avg_neural_forward_passes"]
            )

            single_mode_counts.append(
                compute_stats["single_mode_count"]
            )

            restore_mode_counts.append(
                compute_stats["restore_mode_count"]
            )

            backup_mode_counts.append(
                compute_stats["backup_mode_count"]
            )

            tmr_mode_counts.append(
                compute_stats["tmr_mode_count"]
            )

            fallback_mode_counts.append(
                compute_stats["fallback_mode_count"]
            )

        else:

            steps_completed = step + 1

            if condition_name == "control":

                forwards = steps_completed * 1

            elif condition_name == "checkpoint":

                forwards = steps_completed * 1

            elif condition_name == "tmr":

                forwards = steps_completed * 3

            elif condition_name == "hybrid":

                forwards = steps_completed * 2

            elif condition_name == "meta":

                forwards = steps_completed * 1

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

            single_mode_counts.append(
                steps_completed
                if condition_name in [
                    "control",
                    "checkpoint",
                    "meta"
                ]
                else 0
            )

            restore_mode_counts.append(0)
            backup_mode_counts.append(0)

            tmr_mode_counts.append(
                steps_completed
                if condition_name == "tmr"
                else 0
            )

            fallback_mode_counts.append(0)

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
        "restores": meta_agent.restore_count
        if condition_name == "meta"
        else 0,
        "rollbacks": meta_agent.rollback_count
        if condition_name == "meta"
        else 0,

        "mean_neural_forward_count":
            np.mean(neural_forward_counts),

        "mean_control_steps":
            np.mean(control_step_counts),

        "avg_neural_forward_passes":
            np.mean(avg_forward_passes),

        "mean_single_mode_count":
            np.mean(single_mode_counts),

        "mean_restore_mode_count":
            np.mean(restore_mode_counts),

        "mean_backup_mode_count":
            np.mean(backup_mode_counts),

        "mean_tmr_mode_count":
            np.mean(tmr_mode_counts),

        "mean_fallback_mode_count":
            np.mean(fallback_mode_counts),
    }


# =========================
# COLLECT TRAJECTORY
# =========================

def collect_trajectory(condition_name):

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    env.seed(0)

    effective_radiation_rate = get_effective_radiation_rate()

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

        if random.random() < effective_radiation_rate:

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

        if condition_name in ["tmr", "hybrid", "adaptive"]:

            action = model.forward(state)

        else:

            action = model(state)

        if condition_name == "control":

            neural_forward_this_step = 1

        elif condition_name == "checkpoint":

            neural_forward_this_step = 1

        elif condition_name == "tmr":

            neural_forward_this_step = 3

        elif condition_name == "hybrid":

            neural_forward_this_step = 2

        elif condition_name == "meta":

            neural_forward_this_step = 1

        elif condition_name == "adaptive":

            neural_forward_this_step = None

        # elif condition_name == "adaptive_recovery":

        #     neural_forward_this_step == 4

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

        checkpoint_results = run_condition("checkpoint")

        tmr_results = run_condition(
            "tmr",
           # ideal_traj
        )

        # meta_results = run_condition(
        #     "meta",
        #    # ideal_traj
        # )

        hybrid_results = run_condition(
            "hybrid",
           # ideal_traj
        )

        adaptive_results = run_condition("adaptive")
    
        all_timeline_logs.extend(
            control_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            checkpoint_results["timeline_logs"]
        )

        all_timeline_logs.extend(
            tmr_results["timeline_logs"]
        )

        # all_timeline_logs.extend(
        #     meta_results["timeline_logs"]
        # )

        all_timeline_logs.extend(
            hybrid_results["timeline_logs"]
        )

        all_timeline_logs.extend(adaptive_results["timeline_logs"])

        conditions = {

            "control": control_results,
            "checkpoint": checkpoint_results,
            "tmr": tmr_results,
          #  "meta": meta_results,
            "hybrid": hybrid_results,
            "adaptive": adaptive_results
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

                "mean_single_mode_count":
                    results["mean_single_mode_count"],

                "mean_restore_mode_count":
                    results["mean_restore_mode_count"],

                "mean_backup_mode_count":
                    results["mean_backup_mode_count"],

                "mean_tmr_mode_count":
                    results["mean_tmr_mode_count"],

                "mean_fallback_mode_count":
                    results["mean_fallback_mode_count"],
            })

        # TEMPORARILY commenting out bar graph plotting to test new adaptive redundancy architecture
        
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

print(
    "\nRunning experiment...\n"
)

run_severity_sweep()