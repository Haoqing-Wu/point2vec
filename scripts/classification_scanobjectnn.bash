#!/bin/bash
#SBATCH --job-name=p2v-cls-sc
#SBATCH --no-requeue
#SBATCH --time=2-00:00
#SBATCH --begin=now
#SBATCH --signal=TERM@120
#SBATCH --output=slurm_logs/%j_%n_%x.txt

set -e

python -m point2vec.tasks.classification fit --config "configs/classification/scanobjectnn.yaml" --config "configs/classification/_pretrained.yaml" --config "configs/wandb/classification_scanobjectnn.yaml" --model.pretrained_ckpt_path "point2vec-Pretraining-ShapeNet-PCP-Refiner/wz6oxnr4/checkpoints/epoch=299-step=24300.ckpt" --model.cls_head_pooling "mean+max+cls_token" "$@"