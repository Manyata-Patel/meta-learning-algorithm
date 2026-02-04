import torch
from torch import optim
from torchvision import datasets, transforms
from src.models.navigation_model import NavigationCNN
from src.radiation_env import inject_seu
from src.meta_agent import MetaAgent
from src.evaluate import evaluate_system

print("\nStarting SEU Simulation Experiment...\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# Load data
transform = transforms.Compose([transforms.ToTensor()])
print("📦 Loading MNIST dataset...")
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=1000, shuffle=False)
print("Dataset loaded.\n")


# Build model
model = NavigationCNN(num_classes=10).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
print("Model initialized and optimizer ready.\n")

# Train briefly for baseline
print("Training baseline model for 1 epoch...")
for epoch in range(1):
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = torch.nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        optimizer.step()
        if i % 200 == 0:
            print(f"Batch {i}: Loss = {loss.item():.4f}")
print("Baseline training complete.\n")

# Meta-agent setup
agent = MetaAgent(model)
import src.radiation_env as radiation_env

# Run the SEU detection and repair simulation
print("⚡ Beginning radiation fault simulation...\n")
evaluate_system(model, agent, radiation_env, (train_loader, test_loader), optimizer, device)

print("\nExperiment complete! Check the printed logs above for results.\n")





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
