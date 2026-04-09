#!/bin/bash
#SBATCH --job-name=p2v-dino-dv-asym
#SBATCH --no-requeue
#SBATCH --time=2-00:00
#SBATCH --begin=now
#SBATCH --signal=TERM@120
#SBATCH --output=slurm_logs/%j_%n_%x.txt

set -e

python -m point2vec.pretrain_dino_dv_asym fit --config "configs/pretraining/shapenet_dino_dv_asym.yaml" --config "configs/wandb/pretraining_shapenet_dino_dv_asym.yaml" --trainer.devices=[0] --trainer.check_val_every_n_epoch=10 --data.in_memory true "$@"
