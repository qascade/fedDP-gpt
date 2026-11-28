import glob
import json
import os
import sys

import matplotlib.pyplot as plt

# Run "python plot.py" for the first set, or "python plot.py _dropout0.2" for the dropout set.
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""

BASE_LABELS = {
    "central_speaker_seed0": "Central, all text together",
    "local_speaker_seed0": "Local, Gloucester alone",
    "fedavg_even_seed0": "FedAvg, even split",
    "fedavg_speaker_seed0": "FedAvg, split by speaker",
    "feddf_even_seed0": "FedDF, even split",
    "feddf_speaker_seed0": "FedDF, split by speaker",
}
LABELS = {name + SUFFIX: label for name, label in BASE_LABELS.items()}

results = {}
for path in sorted(glob.glob("results/*.json")):
    with open(path) as f:
        result = json.load(f)
    results[result["name"]] = result

os.makedirs("figures", exist_ok=True)

plt.figure(figsize=(8, 5))
for name, label in LABELS.items():
    if name in results:
        history = results[name]["history"]
        plt.plot(range(1, len(history) + 1), history, label=label)
plt.xlabel("Round")
plt.ylabel("Test loss")
plt.title("Test loss after each round")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(f"figures/loss_curves{SUFFIX}.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(8, 5))
names = [name for name in LABELS if name in results]
best = [results[name]["best_loss"] for name in names]
finals = [results[name]["final_loss"] for name in names]
rows = range(len(names))
plt.barh([i - 0.2 for i in rows], best, height=0.4, label="Best during training")
plt.barh([i + 0.2 for i in rows], finals, height=0.4, label="At the last round")
for i in rows:
    plt.text(best[i] + 0.01, i - 0.2, f"{best[i]:.3f}", va="center", fontsize=8)
    plt.text(finals[i] + 0.01, i + 0.2, f"{finals[i]:.3f}", va="center", fontsize=8)
plt.yticks(list(rows), [LABELS[name] for name in names])
plt.xlabel("Test loss, lower is better")
plt.xlim(0, max(finals + best) * 1.15)
plt.gca().invert_yaxis()
plt.legend(loc="lower right")
plt.savefig(f"figures/final_loss{SUFFIX}.png", dpi=150, bbox_inches="tight")

print(f"saved figures/loss_curves{SUFFIX}.png and figures/final_loss{SUFFIX}.png")
