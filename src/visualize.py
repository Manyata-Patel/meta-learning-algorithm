import matplotlib.pyplot as plt


# =========================
# TRAJECTORY PLOT
# =========================

def plot(

    control_traj,
    tmr_traj,
    meta_traj,
    hybrid_traj,
    goal,
    save_path=None
):

    plt.figure(figsize=(7, 7))

    cx = [p[0] for p in control_traj]
    cy = [p[1] for p in control_traj]

    tx = [p[0] for p in tmr_traj]
    ty = [p[1] for p in tmr_traj]

    mx = [p[0] for p in meta_traj]
    my = [p[1] for p in meta_traj]

    hx = [p[0] for p in hybrid_traj]
    hy = [p[1] for p in hybrid_traj]

    plt.plot(
        cx,
        cy,
        label="Control",
        linewidth=2
    )

    plt.plot(
        tx,
        ty,
        label="TMR",
        linewidth=2
    )

    plt.plot(
        mx,
        my,
        label="Meta-Agent",
        linewidth=2
    )

    plt.plot(
        hx,
        hy,
        label="Hybrid",
        linewidth=2
    )

    plt.scatter(
        cx[0],
        cy[0],
        marker="o",
        s=100,
        label="Start"
    )

    plt.scatter(
        goal[0],
        goal[1],
        marker="*",
        s=250,
        label="Goal"
    )

    plt.xlabel("X Position")
    plt.ylabel("Y Position")

    plt.title(
        "Navigation Trajectories Under Radiation Faults"
    )

    plt.legend()

    plt.grid(True)

    if save_path:

        plt.savefig(

            save_path,

            dpi=300,
            bbox_inches="tight"
        )

    plt.close()


# =========================
# BAR PLOTS
# =========================

def plot_bar_results(

    control_results,
    tmr_results,
    meta_results,
    hybrid_results,
    save_path=None
):

    labels = [
        "Control",
        "TMR",
        "Meta",
        "Hybrid"
    ]

    success_rates = [

        control_results["success_rate"],
        tmr_results["success_rate"],
        meta_results["success_rate"],
        hybrid_results["success_rate"]
    ]

    mean_deviations = [

        control_results["mean_trajectory_deviation"],
        tmr_results["mean_trajectory_deviation"],
        meta_results["mean_trajectory_deviation"],
        hybrid_results["mean_trajectory_deviation"]
    ]

    # =========================
    # SUCCESS RATE
    # =========================

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        success_rates
    )

    plt.ylabel("Success Rate")

    plt.title(
        "Navigation Success Rate"
    )

    if save_path:

        success_path = save_path.replace(
            ".png",
            "_success.png"
        )

        plt.savefig(

            success_path,

            dpi=300,
            bbox_inches="tight"
        )

    plt.close()

    # =========================
    # ERROR RATE
    # =========================

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        mean_deviations
    )

    plt.ylabel(
        "Mean Trajectory Deviation"
    )

    plt.title(
        "Mean Trajectory Deviation from Nominal"
    )

    if save_path:

        error_path = save_path.replace(
            ".png",
            "_error.png"
        )

        plt.savefig(

            error_path,

            dpi=300,
            bbox_inches="tight"
        )

    plt.close()
