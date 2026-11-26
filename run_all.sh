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
