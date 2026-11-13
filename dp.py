import torch
import torch.nn.functional as F

from data import get_batch
from train import BATCH_SIZE, BLOCK_SIZE

MAX_GRAD_NORM = 1.0


def dp_train_steps(model, data, steps, lr, noise, device):
    # Clip each example's gradient on its own, add them up and add noise. One backward per example, so very slow.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    for _ in range(steps):
        x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE, device)
        summed = [torch.zeros_like(p) for p in params]
        for i in range(BATCH_SIZE):
            logits = model(x[i:i + 1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[i:i + 1].reshape(-1))
            grads = torch.autograd.grad(loss, params)
            norm = torch.sqrt(sum(g.norm() ** 2 for g in grads))
            scale = min(1.0, MAX_GRAD_NORM / (norm.item() + 1e-6))
            for s, g in zip(summed, grads):
                s += g * scale
        for p, s in zip(params, summed):
            p.grad = (s + torch.randn_like(s) * noise * MAX_GRAD_NORM) / BATCH_SIZE
        optimizer.step()
        # TODO no privacy accounting yet, noise is picked by hand
