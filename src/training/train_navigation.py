import torch
from env.space_env import SpaceEnv
from models.navigation_model import NavigationNet

def train_navigation(episodes=800, steps_per_episode=40):
    env = SpaceEnv()
    model = NavigationNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for episode in range(episodes):
        state = torch.tensor(env.reset(), dtype=torch.float32)

        for step in range(steps_per_episode):
            action = model(state)

            # Limit movement
            action = torch.tanh(action) * 0.5

            next_position = state[:2] + action
            goal = state[2:]

            loss = torch.norm(goal - next_position)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Move to next state (detach so graph doesn't explode)
            state = torch.cat([next_position.detach(), goal])

    return model