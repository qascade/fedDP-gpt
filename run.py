import argparse
import json
import os
import time

import torch

from data import build_vocab, decode, encode, load_text, split_by_speaker, split_evenly
from fedavg import run_federated
from model import GPT
from train import evaluate, get_device, train_steps

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["central", "local", "fedavg", "feddf"], required=True)
parser.add_argument("--split", choices=["speaker", "even"], default="speaker")
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--local-steps", type=int, default=50)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--distill-steps", type=int, default=100)
parser.add_argument("--distill-lr", type=float, default=1e-3)
parser.add_argument("--temperature", type=float, default=2.0)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

name = f"{args.method}_{args.split}_seed{args.seed}"
device = get_device()
start = time.time()

text = load_text()
stoi, itos = build_vocab(text)
names, client_speeches, test_speeches, server_speeches = split_by_speaker(text)
if args.split == "even":
    client_speeches = split_evenly(client_speeches)

client_data = [encode("".join(speeches), stoi) for speeches in client_speeches]
test_data = encode("".join(test_speeches), stoi)
server_data = encode("".join(server_speeches), stoi)

torch.manual_seed(args.seed)
model = GPT(len(stoi)).to(device)
print(f"{name}  device {device}  parameters {sum(p.numel() for p in model.parameters()):,}")
print(f"untrained test loss {evaluate(model, test_data, device):.4f}")

history = []
if args.method == "central":
    pooled = torch.cat(client_data)
    for r in range(args.rounds):
        train_steps(model, pooled, args.local_steps * len(client_data), args.lr, device)
        history.append(evaluate(model, test_data, device))
        print(f"round {r + 1:2d}  test loss {history[-1]:.4f}")

elif args.method == "local":
    for r in range(args.rounds):
        train_steps(model, client_data[0], args.local_steps, args.lr, device)
        history.append(evaluate(model, test_data, device))
        print(f"round {r + 1:2d}  test loss {history[-1]:.4f}")

else:
    distill_steps = args.distill_steps if args.method == "feddf" else 0
    history = run_federated(model, client_data, test_data, args.rounds, args.local_steps, args.lr, device,
                            server_data, distill_steps, args.distill_lr, args.temperature)

torch.manual_seed(0)
prompt = encode("ROMEO:\n", stoi).unsqueeze(0).to(device)
model.eval()
with torch.no_grad():
    sample = decode(model.generate(prompt, 400)[0].tolist(), itos)

os.makedirs("results", exist_ok=True)
result = {
    "name": name,
    "args": vars(args),
    "clients": names,
    "client_sizes": [len(d) for d in client_data],
    "test_size": len(test_data),
    "server_size": len(server_data),
    "history": history,
    "final_loss": history[-1],
    "minutes": round((time.time() - start) / 60, 2),
    "sample": sample,
}
with open(f"results/{name}.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"final test loss {history[-1]:.4f}  time {result['minutes']} min")
print(sample)
