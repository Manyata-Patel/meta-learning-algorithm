import copy
import torch
import numpy as np


class MetaAgent:

    def __init__(

        self,
        base_model,

        memory_size=5,
        stability_threshold=3.0,
        confidence_threshold=0.4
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

            # keep memory bounded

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

        # keep rolling window

        if len(self.error_history) > 10:

            self.error_history.pop(0)

        # not enough data yet

        if len(self.error_history) < 3:

            return 1.0

        mean_error = np.mean(
            self.error_history
        )

        std_error = np.std(
            self.error_history
        )

        # avoid division by zero

        if std_error < 1e-5:

            std_error = 1e-5

        z_score = abs(
            current_error - mean_error
        ) / std_error

        confidence = np.exp(
            -0.5 * z_score
        )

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

        return (
            mean_error
            + 2.0 * std_error
        )

    # =====================================================
    # ROLLBACK
    # =====================================================

    def rollback(

        self,
        model
    ):

        if len(self.stable_memory) == 0:

            model.load_state_dict(
                self.base_model.state_dict()
            )

        else:

            best_checkpoint = (
                self.stable_memory[-1]
            )

            model.load_state_dict(
                best_checkpoint
            )

        self.rollback_count += 1

    # =====================================================
    # MAIN SUPERVISOR LOGIC
    # =====================================================

    def supervise(

        self,
        model,
        current_error
    ):

        # -------------------------
        # SAVE STABLE STATES
        # -------------------------

        self.save_stable_state(
            model,
            current_error
        )

        # -------------------------
        # CONFIDENCE
        # -------------------------

        confidence = self.compute_confidence(
            current_error
        )

        # -------------------------
        # DYNAMIC THRESHOLD
        # -------------------------

        threshold = self.adaptive_threshold()

        # -------------------------
        # DETECT INSTABILITY
        # -------------------------

        if (
            current_error > threshold
            or confidence < self.confidence_threshold
        ):

            self.rollback(model)

            self.restore_count += 1

        return {

            "confidence": confidence,
            "threshold": threshold,
            "restores": self.restore_count,
            "rollbacks": self.rollback_count
        }