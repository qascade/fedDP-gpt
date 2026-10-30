import os
import urllib.request

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PATH = "data/input.txt"


def load_text():
    if not os.path.exists(PATH):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL, PATH)
    with open(PATH) as f:
        return f.read()


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos


def encode(text, stoi):
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def get_batch(data, batch_size, block_size, device):
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    text = load_text()
    stoi, itos = build_vocab(text)
    print(len(text), "characters,", len(stoi), "unique")
    print(text[:500])
