
def compute_reward(distance_before, distance_after, action):
    cost = {0:0.0, 1:0.2, 2:0.4}
    return (distance_before - distance_after) - cost[action]




