import torch
import copy
from env.space_env import SpaceEnv
from radiation.radiation_env import inject_seu
from meta.meta_agent import MetaAgent
from meta.meta_state import extract_meta_state
from training.train_navigation import train_navigation
from visualize import plot

# -----------------------------
# Setup
# -----------------------------
env = SpaceEnv()

print("Training navigation model...")
base_model = train_navigation()
meta_agent = MetaAgent(base_model)

# -----------------------------
# Simulation Function
# -----------------------------
def run_simulation(use_meta=False, steps=60):
    env.reset()

    # Copy trained model so both runs start identical
    model = copy.deepcopy(base_model)
    trajectory = []

    for step in range(steps):
        state = torch.tensor(env._get_state(), dtype=torch.float32)

        # Forward pass
        action = model(state)
        # Limit step size (CRUCIAL)
        max_step = 0.5
        action = torch.tanh(action) * max_step

        # Apply radiation corruption AFTER action decision
        inject_seu(model, severity=0.05)

        # Compute next position manually (keep simple)
        next_position = state[:2] + action

        # Update environment position
        env.position = next_position.detach().numpy()
        trajectory.append(env.position.copy())

        # -------------------------
        # META AGENT INTERVENTION
        # -------------------------
        if use_meta:
            goal = torch.tensor(env.goal, dtype=torch.float32)
            distance = torch.norm(goal - next_position)

            meta_state = extract_meta_state(model, distance)
            decision = meta_agent.act(meta_state)

            # Action space:
            # 0 = do nothing
            # 1 = light retrain
            # 2 = restore checkpoint

            if decision == 1:
                # Light repair step
                loss = torch.norm(goal - next_position)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            elif decision == 2:
                meta_agent.restore(model)

        # Stop early if reached goal
        # if torch.norm(torch.tensor(env.goal) - next_position) < 0.5:
        #     break
        print(f"Step {step} | Decision: {decision}")

    return trajectory


# -----------------------------
# Run Both Experiments
# -----------------------------
print("Running simulation WITHOUT meta-agent...")
trajectory_no_meta = run_simulation(use_meta=False)

print("Running simulation WITH meta-agent...")
trajectory_with_meta = run_simulation(use_meta=True)

# -----------------------------
# Visualize
# -----------------------------
plot(trajectory_no_meta, trajectory_with_meta)