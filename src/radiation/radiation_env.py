import torch


def inject_seu(
    model,
    severity=0.1,
    seed=None,
    minimum=1
):

    if seed is not None:
        torch.manual_seed(seed)

    with torch.no_grad():

        for p in model.parameters():

            num_elements = p.numel()

            num_flips = max(
                minimum,
                int(severity * num_elements)
            )

            flat = p.view(-1)

            indices = torch.randint(
                0,
                num_elements,
                (num_flips,)
            )

            # Gradual perturbation instead
            # of catastrophic overwrite
            flat[indices] += (
                torch.randn(num_flips)
                * severity
                * 0.05
            )