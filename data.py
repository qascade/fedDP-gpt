import os
import random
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


def split_speeches(text):
    speeches = []
    for block in text.split("\n\n"):
        name = block.split("\n")[0]
        if name.endswith(":"):
            speeches.append((name[:-1], block + "\n\n"))
    return speeches


def split_by_speaker(text, n_clients=10, test_fraction=0.1, seed=0):
    speeches = split_speeches(text)

    sizes = {}
    for name, speech in speeches:
        sizes[name] = sizes.get(name, 0) + len(speech)
    names = sorted(sizes, key=sizes.get, reverse=True)[:n_clients]
    print("top speakers:", names)

    rng = random.Random(seed)
    client_speeches = []
    test_speeches = []
    for name in names:
        own = [speech for speaker, speech in speeches if speaker == name]
        rng.shuffle(own)
        n_test = int(len(own) * test_fraction)
        # test_speeches += own[-n_test:]
        test_speeches += own[:n_test]
        client_speeches.append(own[n_test:])

    server_speeches = [speech for speaker, speech in speeches if speaker not in names]
    return names, client_speeches, test_speeches, server_speeches


def split_evenly(client_speeches, seed=0):
    # Same pile sizes as the speaker split, but every pile is a random mix of speakers.
    pool = [speech for speeches in client_speeches for speech in speeches]
    random.Random(seed).shuffle(pool)
    targets = [sum(len(s) for s in speeches) for speeches in client_speeches]

    piles = [[] for _ in targets]
    sizes = [0 for _ in targets]
    k = 0
    for speech in pool:
        if sizes[k] >= targets[k] and k < len(piles) - 1:
            k += 1
        piles[k].append(speech)
        sizes[k] += len(speech)
    return piles


def get_batch(data, batch_size, block_size, device):
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    text = load_text()
    stoi, itos = build_vocab(text)
    print(len(text), "characters,", len(stoi), "unique")
    names, clients, test, server = split_by_speaker(text)
    print(clients[0][0])
    print(len(server), "server speeches")
