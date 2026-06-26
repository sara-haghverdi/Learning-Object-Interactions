import torch
import torch.nn as nn


class VICRegLoss(nn.Module):

    def __init__(
        self,
        sim_coeff=25,
        std_coeff=25,
        cov_coeff=1
    ):
        super().__init__()

        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff


    def variance_loss(self, z):

        std = torch.sqrt(
            z.var(dim=0) + 1e-04
        )

        loss = torch.mean(
            torch.relu(1 - std)
        )

        return loss


    def covariance_loss(self, z):

        z = z - z.mean(dim=0)

        cov = (
            z.T @ z
        ) / (z.size(0)-1)

        off_diag = cov[
            ~torch.eye(
                cov.size(0),
                dtype=bool,
                device=z.device
            )
        ]

        return (
            off_diag.pow(2).sum()
            /
            z.size(1)
        )


    def forward(self, z1, z2):

        sim = (
            z1 - z2
        ).pow(2).mean()


        std = (
            self.variance_loss(z1)
            +
            self.variance_loss(z2)
        )


        cov = (
            self.covariance_loss(z1)
            +
            self.covariance_loss(z2)
        )


        loss = (
            self.sim_coeff * sim
            +
            self.std_coeff * std
            +
            self.cov_coeff * cov
        )


        return loss