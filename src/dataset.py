import pandas as pd
import torch
from torch.utils.data import Dataset


class TemporalDataset(Dataset):

    def __init__(self, pickle_path):

        self.data = pd.read_pickle(pickle_path)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data.iloc[idx]

        sequence = list(zip(
            sample["ball"],
            sample["box"],
            sample["cyl"]
        ))

        sequence = torch.tensor(
            sequence,
            dtype=torch.float32
        )

        return sequence