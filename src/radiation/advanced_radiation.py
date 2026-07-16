import torch
import random


def inject_fault(
    model,
    mode="transient",
    severity=0.1,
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



        if mode == "sparse_transient":

            name, p = random.choice(parameters)

            flat = p.view(-1)
            numel = flat.numel()

            index = torch.randint(
                0,
                numel,
                (1,)
            )

            original = flat[index].clone()

            flat[index] += (
                torch.randn_like(flat[index])
                * severity
            )

            restore_data.append(
                (flat, index, original)
            )

            return restore_data

        # =====================================
        # APPLY FAULTS
        # =====================================

        for name, p in parameters:

            flat = p.view(-1)

            numel = flat.numel()

            num_faults = max(
                1,
                int(severity * numel)
            )

            # =====================================
            # TRANSIENT FAULT
            # =====================================

            if mode == "transient":

                indices = torch.randint(
                    0,
                    numel,
                    (num_faults,)
                )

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

                indices = torch.randint(
                    0,
                    numel,
                    (num_faults,)
                )

                flat[indices] += (
                    torch.randn_like(flat[indices])
                    * severity
                    * 0.15
                )

            # =====================================
            # BURST ERROR
            # =====================================

            elif mode == "burst":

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
                    torch.randn(len(indices))
                    * severity
                    * 0.25
                )

            # =====================================
            # DEAD NEURONS
            # =====================================

            elif mode == "dead":

                indices = torch.randint(
                    0,
                    numel,
                    (num_faults,)
                )

                flat[indices] = 0.0

    return restore_data


def restore_transient_faults(
    restore_data
):

    with torch.no_grad():

        for flat, indices, original in restore_data:

            flat[indices] = original