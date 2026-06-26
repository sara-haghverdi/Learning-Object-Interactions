import torch


class TrajectoryAugmentation:

    def __init__(self, noise_std=0.05):

        self.noise_std = noise_std


    def __call__(self, sequence):

        noise = torch.randn_like(sequence)

        noise *= self.noise_std

        return sequence + noise

