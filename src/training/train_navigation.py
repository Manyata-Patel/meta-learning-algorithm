import torch
import torch.nn.functional as F

from env.space_env import SpaceEnv
from models.navigation_model import NavigationNet


def train_navigation(
    episodes=5000,
    steps_per_episode=120
):

    env = SpaceEnv()

    model = NavigationNet()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    for episode in range(episodes):

        state_np = env.reset()

        total_loss = 0

        for step in range(steps_per_episode):

            state = torch.tensor(
                state_np,
                dtype=torch.float32
            )

            action = model(state)

            # Current position
            position = state[:2]

            # Current velocity
            velocity = state[2:4]

            # Goal
            goal = state[4:]

            # Desired direction
            desired_direction = goal - position

            desired_direction = (
                desired_direction
                / (torch.norm(desired_direction) + 1e-6)
            )

            # Desired acceleration
            distance = torch.norm(
                goal - position
            )

            velocity_penalty = 0.5

            target_action = (
                desired_direction
                - velocity * velocity_penalty
            )

            if distance < 2.0:
                target_action *= (
                    distance / 2.0
                )

            target_action = torch.clamp(
                target_action,
                -1.0,
                1.0
            )

            target_action = torch.clamp(
                target_action,
                -1.0,
                1.0
            )

            # Supervised loss
            action_loss = F.mse_loss(
                action,
                target_action
            )

            fuel_loss = (
                0.01
                * torch.norm(action)
            )

            loss = (
                action_loss
                + fuel_loss
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            # Step environment
            next_state, reward, done = env.step(
                action.detach().numpy()
            )

            state_np = next_state

            total_loss += loss.item()

            if done:
                break

        if episode % 100 == 0:

            print(
                f"Episode {episode} | "
                f"Loss: {total_loss:.4f}"
            )

    return model