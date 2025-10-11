from src.meta_agent import MetaAgent
from src.radiation_env import RadiationEnv
from src.navigation_model import NavigationModel

def main():
    print("Initializing deep space meta-learning simulation...")

    # env/agent creation
    env = RadiationEnv()
    base_model = NavigationModel()
    agent = MetaAgent(base_model)

    # run simulation
    env.run_simulation(agent)

if __name__ == "__main__":
    main()
