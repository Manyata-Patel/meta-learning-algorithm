# # stub code
# class NavigationModel:
#     def __init__(self):
#         pass  

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class NavigationModel(nn.Module):
    def __init__(self, input_size = 28*28, hidden_size = 128, output_size = 3):
        super(NavigationModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)


    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def predict(self, x):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            preds = torch.argmax(logits, dim = 1)
        return preds
    
    # returns dataset accuracy
    def evaluate(self, data_loader):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in data_loader:
                preds = self.predict(x)
                correct += (preds == y).sum().item()
                total += y.size(0)
        return correct / total
    
    # uses health check dataset to tune
    def fine_tune(self, data_loader, lr = 0.01, epochs = 1):
        self.train()
        optimizer = optim.SGD(self.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        for epoch in range(epochs):
            for x, y in data_loader:
                optimizer.zero_grad()
                logits = self.forward(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
