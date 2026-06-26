import torch

from src.vicreg import VICRegLoss


loss_fn = VICRegLoss()


z1 = torch.randn(16,64)
z2 = torch.randn(16,64)


loss = loss_fn(z1,z2)


print(loss.item())
