import torch
import copy
from .utils import model_hash

class MetaAgent:
    def __init__(self, baseline_model, lr=0.001, threshold=0.05):
        self.reference_model = copy.deepcopy(baseline_model)
        self.lr = lr
        self.threshold = threshold
        self.last_hash = model_hash(self.reference_model)

    def detect_anomaly(self, model, current_acc, baseline_acc):
        # Check for hash change (bit flips) or accuracy drop
        hash_changed = model_hash(model) != self.last_hash
        acc_drop = (baseline_acc - current_acc) > self.threshold
        return hash_changed or acc_drop

    def repair_model(self, model, optimizer, train_loader, device):
        """Re-trains slightly to recover from SEU damage."""
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        for i, (images, labels) in enumerate(train_loader):
            if i > 5: break  # light retraining only
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        self.last_hash = model_hash(model)
        return model





# dw about this
# class MetaAgent:
#     def __init__(self, base_model):
#         self.model = base_model

#     def detect_and_repair(self, system_integrity):
#         """
#         Simple stub logic: repair if integrity drops below 0.9
#         Returns amount to repair or None.
#         """
#         if system_integrity < 0.9:
#             return 0.1  # repair by 10%
#         return None
