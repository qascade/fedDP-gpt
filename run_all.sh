#!/bin/sh
set -e
mkdir -p logs
python run.py --method central --split speaker | tee logs/central_speaker_seed0.log
python run.py --method local --split speaker | tee logs/local_speaker_seed0.log
python run.py --method fedavg --split even | tee logs/fedavg_even_seed0.log
python run.py --method fedavg --split speaker | tee logs/fedavg_speaker_seed0.log
python run.py --method feddf --split even | tee logs/feddf_even_seed0.log
python run.py --method feddf --split speaker | tee logs/feddf_speaker_seed0.log
python plot.py

# Second set with dropout, 20 rounds
python run.py --method central --split speaker --dropout 0.2 --rounds 20 | tee logs/central_speaker_seed0_dropout0.2.log
python run.py --method local --split speaker --dropout 0.2 --rounds 20 | tee logs/local_speaker_seed0_dropout0.2.log
python run.py --method fedavg --split even --dropout 0.2 --rounds 20 | tee logs/fedavg_even_seed0_dropout0.2.log
python run.py --method fedavg --split speaker --dropout 0.2 --rounds 20 | tee logs/fedavg_speaker_seed0_dropout0.2.log
python run.py --method feddf --split even --dropout 0.2 --rounds 20 | tee logs/feddf_even_seed0_dropout0.2.log
python run.py --method feddf --split speaker --dropout 0.2 --rounds 20 | tee logs/feddf_speaker_seed0_dropout0.2.log
python plot.py _dropout0.2

# Third set, differential privacy on the clients with DP-SGD, short schedule of 10 rounds and 20 local steps
python run.py --method fedavg --split speaker --rounds 10 --local-steps 20 --name fedavg_speaker_short | tee logs/fedavg_speaker_short.log
python run.py --method feddf --split speaker --rounds 10 --local-steps 20 --name feddf_speaker_short | tee logs/feddf_speaker_short.log
python run.py --method fedavg --split speaker --rounds 10 --local-steps 20 --epsilon 8 | tee logs/fedavg_speaker_eps8.log
python run.py --method feddf --split speaker --rounds 10 --local-steps 20 --epsilon 8 | tee logs/feddf_speaker_eps8.log
