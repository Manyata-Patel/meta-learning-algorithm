import copy
import torch
import numpy as np


class MetaAgent:

    def __init__(

        self,
        base_model,

        memory_size=5,
        stability_threshold=3.0,
        confidence_threshold=0.4,

        recovery_efficiency=0.85,
        corruption_accumulation_rate=0.15,
        max_corruption=10.0
    ):

        # =========================
        # BASELINE SAFE MODEL
        # =========================

        self.base_model = copy.deepcopy(
            base_model
        )

        # =========================
        # STABLE CHECKPOINT MEMORY
        # =========================

        self.stable_memory = []

        self.memory_size = memory_size

        # =========================
        # DYNAMIC ERROR TRACKING
        # =========================

        self.error_history = []

        self.stability_threshold = (
            stability_threshold
        )

        # =========================
        # CONFIDENCE SYSTEM
        # =========================

        self.confidence_threshold = (
            confidence_threshold
        )

        # =========================
        # PERSISTENT DAMAGE MODEL
        # =========================

        self.corruption_level = 0.0

        self.recovery_efficiency = (
            recovery_efficiency
        )

        self.corruption_accumulation_rate = (
            corruption_accumulation_rate
        )

        self.max_corruption = max_corruption

        # =========================
        # METRICS
        # =========================

        self.restore_count = 0

        self.rollback_count = 0

    # =====================================================
    # SAVE STABLE STATE
    # =====================================================

    def save_stable_state(

        self,
        model,
        error
    ):

        if error < self.stability_threshold:

            checkpoint = copy.deepcopy(
                model.state_dict()
            )

            self.stable_memory.append(
                checkpoint
            )

            # bounded memory

            if (
                len(self.stable_memory)
                > self.memory_size
            ):

                self.stable_memory.pop(0)

    # =====================================================
    # CONFIDENCE ESTIMATION
    # =====================================================

    def compute_confidence(

        self,
        current_error
    ):

        self.error_history.append(
            current_error
        )

        # rolling window

        if len(self.error_history) > 10:

            self.error_history.pop(0)

        # insufficient history

        if len(self.error_history) < 3:

            return 1.0

        mean_error = np.mean(
            self.error_history
        )

        std_error = np.std(
            self.error_history
        )

        if std_error < 1e-5:

            std_error = 1e-5

        z_score = abs(
            current_error - mean_error
        ) / std_error

        confidence = np.exp(
            -0.5 * z_score
        )

        # =========================
        # CORRUPTION PENALTY
        # =========================

        corruption_penalty = np.exp(
            -0.15 * self.corruption_level
        )

        confidence *= corruption_penalty

        return float(confidence)

    # =====================================================
    # ADAPTIVE THRESHOLD
    # =====================================================

    def adaptive_threshold(self):

        if len(self.error_history) < 5:

            return self.stability_threshold

        mean_error = np.mean(
            self.error_history
        )

        std_error = np.std(
            self.error_history
        )

        # threshold worsens slightly
        # as corruption increases

        corruption_bias = (
            0.2 * self.corruption_level
        )

        return (
            mean_error
            + 2.0 * std_error
            + corruption_bias
        )

    # =====================================================
    # DAMAGE ACCUMULATION
    # =====================================================

    def accumulate_damage(

        self,
        severity
    ):

        self.corruption_level += (
            severity
            * self.corruption_accumulation_rate
        )

        self.corruption_level = min(
            self.corruption_level,
            self.max_corruption
        )

    # =====================================================
    # IMPERFECT ROLLBACK
    # =====================================================

    def rollback(

        self,
        model
    ):

        # -------------------------
        # CHOOSE CHECKPOINT
        # -------------------------

        if len(self.stable_memory) == 0:

            checkpoint = (
                self.base_model.state_dict()
            )

        else:

            checkpoint = (
                self.stable_memory[-1]
            )

        # -------------------------
        # PARTIAL RECOVERY
        # -------------------------

        current_state = model.state_dict()

        repaired_state = {}

        for key in current_state:

            repaired_state[key] = (

                self.recovery_efficiency
                * checkpoint[key]

                +

                (
                    1.0
                    - self.recovery_efficiency
                )

                * current_state[key]
            )

        model.load_state_dict(
            repaired_state
        )

        # -------------------------
        # RECOVERY REDUCES DAMAGE
        # -------------------------

        self.corruption_level *= 0.75

        self.rollback_count += 1

    # =====================================================
    # SAFE MODE
    # =====================================================

    def should_enter_safe_mode(

        self,
        confidence
    ):

        return (
            confidence < 0.25
            or self.corruption_level > 5.0
        )

    # =====================================================
    # MAIN SUPERVISOR LOGIC
    # =====================================================

    def supervise(

        self,
        model,
        current_error,
        radiation_severity=0.0
    ):

        # =========================
        # DAMAGE ACCUMULATION
        # =========================

        self.accumulate_damage(
            radiation_severity
        )

        # =========================
        # SAVE STABLE STATES
        # =========================

        self.save_stable_state(
            model,
            current_error
        )

        # =========================
        # CONFIDENCE
        # =========================

        confidence = self.compute_confidence(
            current_error
        )

        # =========================
        # DYNAMIC THRESHOLD
        # =========================

        threshold = self.adaptive_threshold()

        # =========================
        # INSTABILITY DETECTION
        # =========================

        instability_detected = (

            current_error > threshold

            or

            confidence < self.confidence_threshold
        )

        if instability_detected:

            self.rollback(model)

            self.restore_count += 1

        # =========================
        # SAFE MODE
        # =========================

        safe_mode = self.should_enter_safe_mode(
            confidence
        )

        return {

            "confidence": confidence,

            "threshold": threshold,

            "restores": self.restore_count,

            "rollbacks": self.rollback_count,

            "corruption_level":
                self.corruption_level,

            "safe_mode":
                safe_mode
        }