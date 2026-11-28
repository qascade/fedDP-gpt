import json
import os

import matplotlib.pyplot as plt

RUNS = {
    "fedavg_speaker_short": "FedAvg, no DP",
    "feddf_speaker_short": "FedDF, no DP",
    "fedavg_speaker_seed0_rounds10_steps20_eps8.0": "FedAvg, DP-SGD at epsilon 8",
    "feddf_speaker_seed0_rounds10_steps20_eps8.0": "FedDF, DP-SGD at epsilon 8",
}

os.makedirs("figures", exist_ok=True)
plt.figure(figsize=(8, 5))
for name, label in RUNS.items():
    with open(f"results/{name}.json") as f:
        history = json.load(f)["history"]
    style = "--" if "eps" in name else "-"
    plt.plot(range(1, len(history) + 1), history, style, label=label)
plt.xlabel("Round")
plt.ylabel("Test loss")
plt.title("Privacy set, speaker split, 10 rounds of 20 local steps")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/loss_curves_privacy.png", dpi=150, bbox_inches="tight")
print("saved figures/loss_curves_privacy.png")
