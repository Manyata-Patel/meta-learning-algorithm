from .utils import accuracy

def evaluate_system(model, agent, radiation_env, loaders, optimizer, device):
    train_loader, test_loader = loaders
    baseline_acc = accuracy(model, test_loader, device)
    print(f"Initial accuracy: {baseline_acc:.3f}")

    for epoch in range(1, 6):
        print(f"\nEpoch {epoch}: Injecting SEU...")
        model = radiation_env.inject_seu(model, severity=0.001 * epoch)
        current_acc = accuracy(model, test_loader, device)
        print(f"Accuracy after radiation: {current_acc:.3f}")

        if agent.detect_anomaly(model, current_acc, baseline_acc):
            print("Anomaly detected! Repairing model...")
            model = agent.repair_model(model, optimizer, train_loader, device)
            repaired_acc = accuracy(model, test_loader, device)
            print(f"Repaired accuracy: {repaired_acc:.3f}")

    print("\nSimulation complete.")
