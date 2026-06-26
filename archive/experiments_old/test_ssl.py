import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import torch

from src.ssl import CosineSimilarityLoss


loss_fn = CosineSimilarityLoss()

z1 = torch.randn(8,64)

z2 = z1.clone()

loss = loss_fn(z1,z2)

print(loss.item())

