#!/bin/bash

#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=2G
#SBATCH -G 1
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -t 30

cd /home/secorey/projects/yahtzee-rl

module load miniforge
python -u train.py --no-save-model --batch-size 1024 --max-iters 5000

