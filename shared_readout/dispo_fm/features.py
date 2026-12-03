"""Fixed Fourier state features for continuous-state DiSPO tasks."""

import numpy as np
import torch


FOURIER_DIM = 128


def fourrooms_fourier_features(device='cpu', kernels=None):
    from environments import fourrooms_cells

    coordinates = np.asarray(fourrooms_cells(), dtype=np.float32)
    return fourier_features(coordinates, device, kernels)


def make_fourier_kernels(obs_dim):
    groups, width = FOURIER_DIM // 2, 32
    rng = torch.Generator().manual_seed(0)

    def kernel(shape, fan_in):
        weight = torch.empty(shape, dtype=torch.float32)
        # Flax's default LeCun initialization uses a truncated normal.
        torch.nn.init.trunc_normal_(weight, a=-2., b=2., generator=rng)
        return (weight / (fan_in ** .5 * .8796256610342398)).numpy()

    return (
        kernel((obs_dim, groups * width), obs_dim),
        kernel((groups, width, width), width),
        kernel((groups, width, 1), width),
    )


@torch.no_grad()
def fourier_features(observations, device, kernels=None):
    """DiSPO's fixed grouped RandMLP followed by sine, cosine and bias."""
    groups, width = FOURIER_DIM // 2, 32
    if kernels is None:
        kernels = make_fourier_kernels(observations.shape[1])
    first, second, last = (torch.as_tensor(kernel, device=device) for kernel in kernels)
    features = np.ones((len(observations), FOURIER_DIM + 1), dtype=np.float32)
    for start in range(0, len(observations), 4096):
        batch = torch.as_tensor(observations[start:start + 4096], device=device)
        hidden = (batch @ first).relu().reshape(-1, groups, width).transpose(0, 1)
        phase = ((hidden @ second).relu() @ last).squeeze(-1).T
        features[start:start + len(batch), :-1] = torch.cat((phase.sin(), phase.cos()), dim=1).cpu().numpy()
    return features
