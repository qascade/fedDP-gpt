import torch
import torch.nn.functional as F

from data import get_batch

BATCH_SIZE = 32
BLOCK_SIZE = 64


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_steps(model, data, steps, lr, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def evaluate(model, data, device):
    # Cut the test text into windows that do not overlap and average the loss over every character.
    model.eval()
    n = (len(data) - 1) // BLOCK_SIZE
    x = data[:n * BLOCK_SIZE].view(n, BLOCK_SIZE)
    y = data[1:n * BLOCK_SIZE + 1].view(n, BLOCK_SIZE)
    total = 0.0
    with torch.no_grad():
        for i in range(0, n, 256):
            logits = model(x[i:i + 256].to(device))
            targets = y[i:i + 256].to(device)
            total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item()
    return total / (n * BLOCK_SIZE)


def save_resume(path, model, round_index, history, best_state):
    # Everything needed to continue a run after this round. A fresh optimizer is made every round, so none is saved.
    torch.save({
        "model": model.state_dict(),
        "round": round_index,
        "history": history,
        "best_state": best_state,
        "rng": torch.get_rng_state(),
    }, path)
