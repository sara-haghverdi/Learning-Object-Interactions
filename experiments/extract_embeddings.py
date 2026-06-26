import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import torch
import pandas as pd
from torch.utils.data import DataLoader

from src.dataset import TemporalDataset
from src.transformer import TemporalTransformer


device = "cpu"


dataset = TemporalDataset(
    "../data/generated/raw_scenes.pkl"
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)


model = TemporalTransformer()

model.load_state_dict(
    torch.load(
        "../results/temporal_transformer_ssl.pth",
        map_location=device
    )
)

model.eval()


embeddings = []
metadata = []

raw = pd.read_pickle("../data/generated/raw_scenes.pkl")


with torch.no_grad():

    for i, batch in enumerate(loader):

        batch = batch.to(device)

        z = model(batch)

        embeddings.append(z.squeeze(0).numpy())

        scene = raw.iloc[i]

        metadata.append([
            scene["scenario"]
        ])


# -------------------------
# Save embeddings
# -------------------------
emb_df = pd.DataFrame(embeddings)

meta_df = pd.DataFrame(
    metadata,
    columns=["scenario"]
)

final_df = pd.concat(
    [meta_df, emb_df],
    axis=1
)

final_df.to_csv(
    "../results/ssl_embeddings_full.csv",
    index=False
)

print(final_df.head())
print("\nShape:", final_df.shape)