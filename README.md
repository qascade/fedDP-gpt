# fedDP-gpt

Federated training of a small character-level GPT on Tiny Shakespeare. Each of the 10 speakers with the most lines is a client. Compares FedAvg with FedDF (server-side ensemble distillation), and adds dropout and DP-SGD (Opacus).

The model code is from Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) / ["Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture.

## Setup

```
pip install -r requirements.txt
```

The Tiny Shakespeare text is downloaded to `data/` on the first run.

## Run

```
python run.py --method feddf --split speaker
```

Options:

- `--method` central, local, fedavg, feddf
- `--split` speaker (one speaker per client) or even (same pile sizes, speakers mixed)
- `--dropout 0.2`
- `--epsilon 8` for DP-SGD on the clients
- `--resume` to continue an interrupted run
- `--debug` to print client sizes and per-client losses

`run_all.sh` runs all experiments one after another. `run_kaggle.sh` runs them on a 2-GPU Kaggle machine.

Each run writes `results/<name>.json` and saves the best and final weights to `checkpoints/`. To generate text from a trained model:

```
python chat.py --model feddf_speaker_seed0
```

## Results

Test loss is cross-entropy per character on held-out speeches (lower is better). All runs use seed 0 on 2x T4 (Kaggle).

| Run | Best | Final |
|---|---|---|
| Central | 1.550 | 2.736 |
| Local (Gloucester only) | 2.259 | 3.878 |
| FedAvg, speaker split | 1.609 | 1.672 |
| FedAvg, even split | 1.588 | 1.671 |
| FedDF, speaker split | 1.588 | 1.605 |
| FedDF, even split | 1.556 | 1.582 |
| Central, dropout 0.2 | 1.479 | 1.499 |
| FedAvg, speaker split, no DP (10 rounds) | 2.042 | 2.042 |
| FedAvg, speaker split, DP ε=8 (10 rounds) | 2.628 | 2.628 |
| FedDF, speaker split, no DP (10 rounds) | 2.004 | 2.004 |
| FedDF, speaker split, DP ε=8 (10 rounds) | 2.668 | 2.668 |

![loss curves](figures/loss_curves.png)

![loss curves with dropout](figures/loss_curves_dropout0.2.png)

![loss curves with DP](figures/loss_curves_privacy.png)

Note: report.pdf was written with help from AI.

## References

- McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data, 2017 (FedAvg)
- Lin et al., Ensemble Distillation for Robust Model Fusion in Federated Learning, 2020 (FedDF)
- Hinton et al., Distilling the Knowledge in a Neural Network, 2015
- Abadi et al., Deep Learning with Differential Privacy, 2016
- Caldas et al., LEAF: A Benchmark for Federated Settings, 2018
