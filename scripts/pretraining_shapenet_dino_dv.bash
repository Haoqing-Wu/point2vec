#!/bin/bash
#SBATCH --job-name=p2v-dino-dv
#SBATCH --no-requeue
#SBATCH --time=2-00:00
#SBATCH --begin=now
#SBATCH --signal=TERM@120
#SBATCH --output=slurm_logs/%j_%n_%x.txt

set -e

python -m point2vec.pretrain_dino_dv fit --config "configs/pretraining/shapenet_dino_dv.yaml" --config "configs/wandb/pretraining_shapenet_pcp_refiner.yaml" --ckpt_path "point2vec-Pretraining-ShapeNet-PCP-Refiner/25l240t9/checkpoints/epoch=242-step=19683.ckpt" --trainer.devices=[0] --trainer.check_val_every_n_epoch=10 --data.in_memory true "$@"
