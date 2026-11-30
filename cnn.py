"""Small convolutional classifier with deterministic CPU training."""
import torch
from torch import nn


class ChestCNN:
    def __init__(self, seed=42, epochs=16):
        self.seed = seed
        self.epochs = epochs

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(432, 1),
        )
        images = torch.from_numpy(x.reshape(-1, 1, 28, 28))
        labels = torch.from_numpy(y.astype("float32"))
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=0.001, weight_decay=0.001)
        loss = nn.BCEWithLogitsLoss()
        self.network.train()
        for _ in range(self.epochs):
            for indices in torch.randperm(len(images)).split(96):
                batch = images[indices]
                if torch.rand(()).item() < 0.5:
                    batch = batch.flip(-1)
                optimizer.zero_grad()
                loss(self.network(batch).ravel(), labels[indices]).backward()
                optimizer.step()
        return self

    def decision_function(self, x):
        self.network.eval()
        images = torch.from_numpy(x.reshape(-1, 1, 28, 28))
        with torch.inference_mode():
            return torch.cat([self.network(batch).ravel() for batch in images.split(128)]).numpy()
