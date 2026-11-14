import torch
import torch.nn.functional as F
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from torch.utils.data import DataLoader, TensorDataset

from train import BATCH_SIZE, BLOCK_SIZE

DELTA = 1e-5
MAX_GRAD_NORM = 1.0


def make_windows(data):
    # Every possible window of the client's text is one example for DP-SGD.
    x = data[:-1].unfold(0, BLOCK_SIZE, 1)
    y = data[1:].unfold(0, BLOCK_SIZE, 1)
    return TensorDataset(x, y)


def noise_for_client(n_windows, total_steps, target_epsilon):
    sample_rate = BATCH_SIZE / n_windows
    return get_noise_multiplier(target_epsilon=target_epsilon, target_delta=DELTA,
                                sample_rate=sample_rate, steps=total_steps)


def epsilon_spent(n_windows, total_steps, noise):
    accountant = RDPAccountant()
    accountant.history = [(noise, BATCH_SIZE / n_windows, total_steps)]
    return accountant.get_epsilon(DELTA)


def dp_train_steps(model, windows, steps, lr, noise, device):
    model.train()
    loader = DataLoader(windows, batch_size=BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    private_model, optimizer, loader = PrivacyEngine().make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=noise, max_grad_norm=MAX_GRAD_NORM, poisson_sampling=True,
    )
    private_model.train()

    batches = iter(loader)
    for _ in range(steps):
        x, y = next(batches)
        logits = private_model(x.to(device))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.to(device).reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    private_model.remove_hooks()
