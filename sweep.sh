#!/bin/bash

#SBATCH -N 1
#SBATCH -n 3
#SBATCH --mem-per-cpu=2G
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH --array=0-2
#SBATCH -o logs/sweep_%A_%a.out
#SBATCH -t 45

module load miniforge # Load Python env with PyTorch

total_games=5120000
lr=0.001
beta=0.15
beta_end=0.01
batch_size=1024
hidden_dim=256
lam=0.9
ppo_epochs=4

seeds=(42 1024 16)
lr_end=(0.0001 0.00005 0.00001)

n_seeds=${#seeds[@]}
n_lr_end=${#lr_end[@]}

n_combos=$((n_seeds * n_lr_end))

start=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS))
end=$((start + SLURM_NTASKS))
(( end > n_combos )) && end=$n_combos

mkdir -p logs
echo "task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}: combos ${start}..$((end - 1)) of ${n_combos}"

for (( c = start; c < end; c++ )); do
    i_seed=$((c % n_seeds))
    i_lre=$(((c / n_seeds) % n_lr_end))

    run_seed=${seeds[$i_seed]}
    run_lre=${lr_end[$i_lre]}
    max_iters=$((total_games / batch_size))
    name="lre${run_lre}_seed${run_seed}"

    echo "combo ${c}: ${name} (${max_iters} iters)"

    python -u train.py \
        --max-iters "$max_iters" \
        --lr "$lr" \
        --lr-end "$run_lre" \
        --beta "$beta" \
        --beta-end "$beta_end" \
        --batch-size "$batch_size" \
        --hidden-dim "$hidden_dim" \
        --lam "$lam" \
        --ppo-epochs "$ppo_epochs" \
        --seed "$run_seed" \
        --no-save-model \
        > "logs/${SLURM_ARRAY_JOB_ID}_${name}.log" 2>&1 &
done

wait
