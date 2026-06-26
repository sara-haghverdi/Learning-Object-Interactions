import torch
import torch.nn as nn


class TemporalTransformer(nn.Module):

    def __init__(
        self,
        input_dim=3,
        d_model=64,
        nhead=4,
        num_layers=2
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_dim,
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, x):

        x = self.input_projection(x)

        x = self.encoder(x)

        embedding = x.mean(dim=1)

        return embedding

