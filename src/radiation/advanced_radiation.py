import torch
import random


def inject_fault(
    model,
    mode="transient",
    severity=0.1,
    fault_fraction=0.001,
    burst_size=32,
    target_layer=None,
    seed=None
):

    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)

    restore_data = []

    with torch.no_grad():

        parameters = list(model.named_parameters())

        # =====================================
        # OPTIONAL LAYER TARGETING
        # =====================================

        if target_layer is not None:

            parameters = [

                (name, param)

                for name, param in parameters

                if target_layer in name
            ]

        # fallback if nothing matched

        if len(parameters) == 0:
            parameters = list(model.named_parameters())

        total_elements = sum(
            param.numel()
            for name, param in parameters
        )

        if (
            severity <= 0
            or total_elements == 0
        ):

            return restore_data

        num_faults = max(
            1,
            int(
                severity
                * fault_fraction
                * total_elements
            )
        )

        # =====================================
        # BURST ERROR
        # =====================================

        if mode == "burst":

            name, p = random.choice(
                parameters
            )

            flat = p.view(-1)

            numel = flat.numel()

            burst_size = min(
                burst_size,
                numel
            )

            start = random.randint(
                0,
                max(0, numel - burst_size)
            )

            indices = torch.arange(
                start,
                start + burst_size
            )

            flat[indices] += (
                torch.randn(
                    len(indices),
                    device=flat.device,
                    dtype=flat.dtype
                )
                * severity
                * 0.25
            )

            return restore_data

        global_indices = torch.randint(
            0,
            total_elements,
            (num_faults,)
        )

        # =====================================
        # APPLY SPARSE FAULTS
        # =====================================

        offset = 0

        for name, p in parameters:

            flat = p.view(-1)

            numel = flat.numel()

            mask = (
                (global_indices >= offset)
                & (global_indices < offset + numel)
            )

            if not torch.any(mask):

                offset += numel
                continue

            indices = (
                global_indices[mask]
                - offset
            )

            # =====================================
            # TRANSIENT FAULT
            # =====================================

            if mode == "transient":

                original = flat[indices].clone()

                flat[indices] += (
                    torch.randn_like(flat[indices])
                    * severity
                    * 0.05
                )

                restore_data.append(
                    (flat, indices, original)
                )

            # =====================================
            # PERSISTENT CORRUPTION
            # =====================================

            elif mode == "persistent":

                flat[indices] += (
                    torch.randn_like(flat[indices])
                    * severity
                    * 0.15
                )

            # =====================================
            # DEAD NEURONS
            # =====================================

            elif mode == "dead":

                flat[indices] = 0.0

            offset += numel

    return restore_data


def restore_transient_faults(
    restore_data
):

    with torch.no_grad():

        for flat, indices, original in restore_data:

            flat[indices] = original
