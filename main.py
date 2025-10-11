import torch
from torch.utils.data import DataLoader, TensorDataset
from src.navigation_model import NavigationModel
from src.meta_agent import MetaAgent
from src.utils import log
import numpy as np

def apply_radiation(model, corruption_rate = 0.01):
    with torch.no_grad():
        for param in model.parameters():
            mask = torch.rand_like(param) < corruption_rate
            param[mask] += -1
        log(f"Radiation applied: {corruption_rate * 100}% of weights inverted.")

def create_dummy_data(samples = 500, input_size = 28*28, num_classes = 3):
    X = torch.rand(samples, input_size)
    Y = torch.randint(0, num_classes, (samples,))
    return TensorDataset(X, Y)

def run_experiment(steps = 20, corruption_rate = 0.01):
    #datasets:
    test_data = DataLoader(create_dummy_data(), batch_size=32)
    health_check_data = DataLoader(create_dummy_data(100), batch_size=32)

    # model/agent:
    model = NavigationModel()
    agent = MetaAgent(model, health_check_data)

    accuracy_log = []

    for step in range(steps):
        log(f"\n--- Step {step+1} ---")
        apply_radiation(model, corruption_rate)
        agent.moniter_and_repair(test_data)
        acc = model.evaluate(test_data)
        log(f"Post-step accuracy: {acc*100:.2f}%")
        accuracy_log.append(acc)

    return accuracy_log

if __name__ == "__main__":
    log("Starting self-healing.")
    run_experiment()
    log("Experiment concluded successfully.")



# b code:
# from src.meta_agent import MetaAgent
# from src.radiation_env import RadiationEnv
# from src.navigation_model import NavigationModel

# def main():
#     print("Initializing deep space meta-learning simulation...")

#     # env/agent creation
#     env = RadiationEnv()
#     base_model = NavigationModel()
#     agent = MetaAgent(base_model)

#     # run simulation
#     env.run_simulation(agent)

# if __name__ == "__main__":
#     main()
