import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import torch
from torch.utils.data import DataLoader

from src.dataset import TemporalDataset
from src.transformer import TemporalTransformer
from src.augment import TrajectoryAugmentation
from src.vicreg import VICRegLoss


device = "cpu"

dataset = TemporalDataset(
    "../data/generated/raw_scenes.pkl"
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

model = TemporalTransformer().to(device)

augment = TrajectoryAugmentation()

criterion = VICRegLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

epochs = 20

for epoch in range(epochs):

    total_loss = 0

    for batch in loader:

        batch = batch.to(device)

        x1 = augment(batch)
        x2 = augment(batch)

        z1 = model(x1)
        z2 = model(x2)

        loss = criterion(z1, z2)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1:02d} | Loss = {total_loss/len(loader):.5f}"
    )
    
torch.save(
    model.state_dict(),
    "../results/temporal_transformer_ssl.pth"
)

print("Model saved")    