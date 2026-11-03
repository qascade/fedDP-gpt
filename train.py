import torch
import torch.nn.functional as F

from data import build_vocab, encode, get_batch, load_text
from model import GPT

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
    for step in range(steps):
        x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f}")
    return loss.item()


def evaluate(model, data, device, n_batches=20):
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE, device)
        logits = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    return total / n_batches


if __name__ == "__main__":
    text = load_text()
    stoi, itos = build_vocab(text)
    data = encode(text, stoi)
    device = get_device()
    model = GPT(len(stoi)).to(device)
    print("before", evaluate(model, data, device))
    train_steps(model, data, 500, 3e-3, device)
    print("after", evaluate(model, data, device))
