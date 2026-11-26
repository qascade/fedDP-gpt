import glob
import json
import os

import matplotlib.pyplot as plt

LABELS = {
    "central_speaker_seed0": "Central, all text together",
    "local_speaker_seed0": "Local, Gloucester alone",
    "fedavg_even_seed0": "FedAvg, even split",
    "fedavg_speaker_seed0": "FedAvg, split by speaker",
    "feddf_even_seed0": "FedDF, even split",
    "feddf_speaker_seed0": "FedDF, split by speaker",
}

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
plt.savefig("figures/loss_curves.png", dpi=150, bbox_inches="tight")
plt.show()
