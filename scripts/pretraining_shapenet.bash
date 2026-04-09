#!/bin/bash
#SBATCH --job-name=p2v-pre-sh
#SBATCH --no-requeue
#SBATCH --time=2-00:00
#SBATCH --begin=now
#SBATCH --signal=TERM@120
#SBATCH --output=slurm_logs/%j_%n_%x.txt

set -e

python -m point2vec.__main__ fit --config "configs/pretraining/shapenet.yaml" --config "configs/wandb/pretraining_shapenet_pcp_refiner.yaml" --ckpt_path "point2vec-Pretraining-ShapeNet-PCP-Refiner/jtojfake/checkpoints/epoch=222-step=18063.ckpt" "$@"