import matplotlib.pyplot as plt

def plot(control_traj, tmr_traj, meta_traj, goal):

    plt.figure(figsize=(7,7))

    # Convert trajectories
    cx = [p[0] for p in control_traj]
    cy = [p[1] for p in control_traj]

    tx = [p[0] for p in tmr_traj]
    ty = [p[1] for p in tmr_traj]

    mx = [p[0] for p in meta_traj]
    my = [p[1] for p in meta_traj]

    # Plot paths
    plt.plot(cx, cy, label="Control (No Protection)", linewidth=2)
    plt.plot(tx, ty, label="TMR", linewidth=2)
    plt.plot(mx, my, label="Meta-Agent Repair", linewidth=2)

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
    control,
    tmr,
    meta
):

    labels = [
        "Control",
        "TMR",
        "Meta"
    ]

    mean_errors = [
        control["mean_error"],
        tmr["mean_error"],
        meta["mean_error"]
    ]

    std_errors = [
        control["std_error"],
        tmr["std_error"],
        meta["std_error"]
    ]

    success_rates = [
        control["success_rate"],
        tmr["success_rate"],
        meta["success_rate"]
    ]

    # ERROR BAR PLOT
    plt.figure(figsize=(8, 6))

    plt.bar(
        labels,
        mean_errors,
        yerr=std_errors,
        capsize=10
    )

    plt.ylabel("Average Trajectory Error")

    plt.title(
        "Radiation Robustness Comparison"
    )

    plt.grid(True)

    plt.show(block=False)
    plt.pause(3)
    plt.close()

    # SUCCESS RATE PLOT
    plt.figure(figsize=(8, 6))

    plt.bar(
        labels,
        success_rates
    )

    plt.ylabel("Mission Success Rate")

    plt.ylim(0, 1)

    plt.title(
        "Mission Success Under Radiation"
    )

    plt.grid(True)

    plt.show(block=False)
    plt.pause(3)
    plt.close()