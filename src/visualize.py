import matplotlib.pyplot as plt

def plot(control_traj, tmr_traj, meta_traj, hybrid_traj, goal):

    plt.figure(figsize=(7,7))

    # Convert trajectories
    cx = [p[0] for p in control_traj]
    cy = [p[1] for p in control_traj]

    tx = [p[0] for p in tmr_traj]
    ty = [p[1] for p in tmr_traj]

    mx = [p[0] for p in meta_traj]
    my = [p[1] for p in meta_traj]

    hx = [p[0] for p in hybrid_traj]
    hy = [p[1] for p in hybrid_traj]

    # Plot paths
    plt.plot(cx, cy, label="Control (No Protection)", linewidth=2)
    plt.plot(tx, ty, label="TMR", linewidth=2)
    plt.plot(mx, my, label="Meta-Agent Repair", linewidth=2)
    plt.plot(hx, hy, label="Hybrid", linewidth=2)

    # Start + goal markers
    plt.scatter(cx[0], cy[0], marker="o", s=100, label="Start")
    plt.scatter(goal[0], goal[1], marker="*", s=250, label="Goal")

    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.title("Spacecraft Navigation Under Radiation Faults")
    plt.legend()
    plt.grid(True)

    plt.show(block=False)
    plt.pause(3)
    plt.close()


def plot_bar_results(
    control_results,
    tmr_results,
    meta_results,
    hybrid_results
):

    import matplotlib.pyplot as plt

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

    mean_errors = [
        control_results["mean_error"],
        tmr_results["mean_error"],
        meta_results["mean_error"],
        hybrid_results["mean_error"]
    ]

    # -------------------------
    # SUCCESS RATE PLOT
    # -------------------------

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        success_rates
    )

    plt.ylabel("Success Rate")

    plt.title(
        "Navigation Success Rate vs Fault Tolerance Method"
    )

    # plt.ylim(0, 1.05)

    plt.show()

    # -------------------------
    # MEAN ERROR PLOT
    # -------------------------

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        mean_errors
    )

    plt.ylabel("Mean Navigation Error")

    plt.title(
        "Mean Navigation Error vs Fault Tolerance Method"
    )

    plt.show()