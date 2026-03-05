import torch
import matplotlib.pyplot as plt
import copy
from radiation.radiation_env import inject_seu
from models.tmr_navigation import TMRNavigation
from meta.meta_agent import MetaAgent
from env.space_env import SpaceEnv

def plot(base_model):

    env = SpaceEnv()
    seed = 42
    severity = 0.02
    steps = 60

    def simulate(condition):

        env.reset()

        if condition == "control":
            model = copy.deepcopy(base_model)
            inject_seu(model, severity, seed)

        elif condition == "tmr":
            tmr = TMRNavigation(base_model)
            for m in tmr.models:
                inject_seu(m, severity, seed)
            model = tmr

        elif condition == "meta":
            model = copy.deepcopy(base_model)
            inject_seu(model, severity, seed)
            meta_agent = MetaAgent(base_model)

        trajectory = []
        state = torch.tensor(env.reset(), dtype=torch.float32)

        for step in range(steps):

            if condition == "tmr":
                action = model.forward(state)
            else:
                action = model(state)

            action = torch.tanh(action) * 0.5
            next_position = state[:2] + action
            goal = state[2:]

            if condition == "meta":
                error = torch.norm(goal - next_position)
                if error.item() > 5.0:
                    meta_agent.restore(model)

            trajectory.append(next_position.detach().numpy())
            state = torch.cat([next_position.detach(), goal])

        return trajectory

    control = simulate("control")
    tmr = simulate("tmr")
    meta = simulate("meta")

    plt.figure()
    plt.plot([p[0] for p in control], [p[1] for p in control], label="Control")
    plt.plot([p[0] for p in tmr], [p[1] for p in tmr], label="TMR")
    plt.plot([p[0] for p in meta], [p[1] for p in meta], label="Meta-Agent")
    plt.scatter(10, 10, marker="*", s=200)
    plt.legend()
    plt.title("Navigation Under Radiation")
    plt.show()