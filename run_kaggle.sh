#!/bin/bash
# Runs all 16 experiments on a Kaggle GPU machine, two streams per GPU.
mkdir -p logs
if [ "$(nvidia-smi -L | wc -l)" -ge 2 ]; then G1=cuda:1; else G1=cuda:0; fi
G0=cuda:0

# Download the text once before the parallel streams start.
python -c "import data; data.load_text()"

run() {
    name=$1; shift
    python run.py "$@" > logs/$name.log 2>&1 && echo "finished $name" || echo "FAILED $name, see logs/$name.log"
}

( run feddf_speaker   --method feddf  --split speaker --device $G0
  run fedavg_even     --method fedavg --split even    --device $G0
  run central         --method central                --device $G0
  run fedavg_eps8     --method fedavg --split speaker --rounds 10 --local-steps 20 --epsilon 8 --device $G0 ) &

( run feddf_even_dropout     --method feddf  --split even    --dropout 0.2 --rounds 20 --device $G0
  run fedavg_speaker_dropout --method fedavg --split speaker --dropout 0.2 --rounds 20 --device $G0
  run local                  --method local                                            --device $G0
  run fedavg_short           --method fedavg --split speaker --rounds 10 --local-steps 20 --name fedavg_speaker_short --device $G0 ) &

( run feddf_even      --method feddf   --split even    --device $G1
  run fedavg_speaker  --method fedavg  --split speaker --device $G1
  run central_dropout --method central --dropout 0.2 --rounds 20 --device $G1
  run feddf_eps8      --method feddf   --split speaker --rounds 10 --local-steps 20 --epsilon 8 --device $G1 ) &

( run feddf_speaker_dropout --method feddf  --split speaker --dropout 0.2 --rounds 20 --device $G1
  run fedavg_even_dropout   --method fedavg --split even    --dropout 0.2 --rounds 20 --device $G1
  run local_dropout         --method local  --dropout 0.2 --rounds 20                 --device $G1
  run feddf_short           --method feddf  --split speaker --rounds 10 --local-steps 20 --name feddf_speaker_short --device $G1 ) &

wait
python plot.py
python plot.py _dropout0.2
