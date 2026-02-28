import matplotlib.pyplot as plt

def plot(traj1, traj2):
    t1 = list(zip(*traj1))
    t2 = list(zip(*traj2))

    plt.plot(t1[0], t1[1], label="Without Meta-Agent", linestyle="--")
    plt.plot(t2[0], t2[1], label="With Meta-Agent", linewidth=2)
    plt.scatter([0,10],[0,10])
    plt.legend()
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.title("Radiation-Induced Navigation Drift vs Meta-Learning Recovery")
    plt.show()