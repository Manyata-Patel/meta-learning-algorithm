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

    plt.show()