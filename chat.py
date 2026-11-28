import argparse
import glob

import torch

from data import build_vocab, decode, encode, load_text
from model import GPT

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="central_speaker_chat", help="name of a file in checkpoints/, without .pt")
parser.add_argument("--length", type=int, default=400, help="how many characters to write")
parser.add_argument("--temperature", type=float, default=0.8, help="lower is safer, higher is wilder")
args = parser.parse_args()

text = load_text()
stoi, itos = build_vocab(text)

model = GPT(len(stoi))
model.load_state_dict(torch.load(f"checkpoints/{args.model}.pt", map_location="cpu", weights_only=True))
model.eval()

names = [p[12:-3] for p in sorted(glob.glob("checkpoints/*.pt")) if not p.endswith("_resume.pt")]
print("Available models:", ", ".join(names))
print(f"Using {args.model}. Type the start of a speech, such as ROMEO: and press Enter.")
print("Use \\n for a new line. Press Enter on an empty line to quit.\n")

while True:
    prompt = input("> ")
    if not prompt:
        break
    prompt = prompt.replace("\\n", "\n")
    prompt = "".join(ch for ch in prompt if ch in stoi)
    if not prompt.endswith("\n") and prompt.endswith(":"):
        prompt += "\n"

    idx = encode(prompt, stoi).unsqueeze(0)
    with torch.no_grad():
        out = model.generate(idx, args.length, args.temperature)
    print(decode(out[0].tolist(), itos))
    print()
