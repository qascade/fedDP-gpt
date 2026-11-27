import argparse
import copy
import json
import os
import time

import torch

import warnings

from data import build_vocab, decode, encode, get_batch, load_text, split_by_speaker, split_evenly
from dp import epsilon_spent, make_windows, noise_for_client
from fedavg import run_federated
from model import GPT
from train import evaluate, get_device, save_resume, train_steps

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
parser.add_argument("--name", default=None)
parser.add_argument("--device", default=None)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--epsilon", type=float, default=0.0)
parser.add_argument("--resume", action="store_true", help="continue from the last finished round")
parser.add_argument("--debug", action="store_true", help="print client sizes, batch shapes and per client losses")
args = parser.parse_args()

name = args.name or f"{args.method}_{args.split}_seed{args.seed}"
if args.dropout > 0 and not args.name:
    name += f"_dropout{args.dropout}"
if args.epsilon > 0 and not args.name:
    name += f"_rounds{args.rounds}_steps{args.local_steps}_eps{args.epsilon}"
device = args.device or get_device()
start = time.time()

text = load_text()
stoi, itos = build_vocab(text)
names, client_speeches, test_speeches, server_speeches = split_by_speaker(text)
if args.split == "even":
    client_speeches = split_evenly(client_speeches)

client_data = [encode("".join(speeches), stoi) for speeches in client_speeches]
test_data = encode("".join(test_speeches), stoi)
server_data = encode("".join(server_speeches), stoi)

if args.debug:
    for client_name, data in zip(names, client_data):
        print(f"  {client_name:16s} {len(data):6d} characters")
    print(f"  test {len(test_data)} characters, server {len(server_data)} characters")
    x, y = get_batch(client_data[0], 32, 64, "cpu")
    print(f"  one batch x {tuple(x.shape)} y {tuple(y.shape)}")

torch.manual_seed(args.seed)
model = GPT(len(stoi), dropout=args.dropout).to(device)
print(f"{name}  device {device}  parameters {sum(p.numel() for p in model.parameters()):,}")
print(f"untrained test loss {evaluate(model, test_data, device):.4f}")

history = []
best_state = None
start_round = 0
os.makedirs("checkpoints", exist_ok=True)
resume_file = f"checkpoints/{name}_resume.pt"
if args.resume and os.path.exists(resume_file):
    saved = torch.load(resume_file, weights_only=False)
    model.load_state_dict(saved["model"])
    history = saved["history"]
    best_state = saved["best_state"]
    start_round = saved["round"] + 1
    torch.set_rng_state(saved["rng"])
    print(f"resuming after round {start_round}")

if args.method == "central":
    pooled = torch.cat(client_data)
    for r in range(start_round, args.rounds):
        train_steps(model, pooled, args.local_steps * len(client_data), args.lr, device)
        history.append(evaluate(model, test_data, device))
        if history[-1] == min(history):
            best_state = copy.deepcopy(model.state_dict())
        print(f"round {r + 1:2d}  test loss {history[-1]:.4f}", flush=True)
        save_resume(resume_file, model, r, history, best_state)

elif args.method == "local":
    for r in range(start_round, args.rounds):
        train_steps(model, client_data[0], args.local_steps, args.lr, device)
        history.append(evaluate(model, test_data, device))
        if history[-1] == min(history):
            best_state = copy.deepcopy(model.state_dict())
        print(f"round {r + 1:2d}  test loss {history[-1]:.4f}", flush=True)
        save_resume(resume_file, model, r, history, best_state)

else:
    distill_steps = args.distill_steps if args.method == "feddf" else 0
    client_windows, noises = None, None
    if args.epsilon > 0:
        warnings.filterwarnings("ignore")
        total_steps = args.rounds * args.local_steps
        client_windows = [make_windows(data) for data in client_data]
        noises = [noise_for_client(len(w), total_steps, args.epsilon) for w in client_windows]
        epsilons = [epsilon_spent(len(w), total_steps, z) for w, z in zip(client_windows, noises)]
        print("noise multipliers", [round(z, 3) for z in noises])
        print("epsilon per client", [round(e, 3) for e in epsilons])
    history, best_state = run_federated(model, client_data, test_data, args.rounds, args.local_steps, args.lr, device,
                            server_data, distill_steps, args.distill_lr, args.temperature,
                            client_windows, noises,
                            start_round, history, best_state, resume_file, args.debug)

torch.manual_seed(0)
prompt = encode("ROMEO:\n", stoi).unsqueeze(0).to(device)
model.eval()
with torch.no_grad():
    sample = decode(model.generate(prompt, 400)[0].tolist(), itos)

# Save the model from the round with the lowest test loss, which is what early stopping would keep.
torch.save(best_state, f"checkpoints/{name}.pt")
torch.save(model.state_dict(), f"checkpoints/{name}_final.pt")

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
    "best_loss": min(history),
    "minutes": round((time.time() - start) / 60, 2),
    "sample": sample,
}
if args.epsilon > 0:
    result["noise_multipliers"] = noises
    result["epsilon_per_client"] = epsilons
    result["delta"] = 1e-5
    result["max_grad_norm"] = 1.0
with open(f"results/{name}.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"final test loss {history[-1]:.4f}  time {result['minutes']} min")
print(sample)
