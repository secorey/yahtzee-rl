#!/bin/bash

#SBATCH -N 1
#SBATCH -n 3
#SBATCH --mem-per-cpu=2G
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G l40s:1
#SBATCH --array=0-7
#SBATCH -o logs/sweep_%A_%a.out
#SBATCH -t 45

module load miniforge

# Sweep:
total_games=5120000
lr=0.001
beta=0.15
batch_size=1024
hidden_dim=(256 512)
lam=(0.9 0.95 0.98) # Worst: 0.98
ppo_epochs=(4 8) # Best: 4
beta_end=(0 0.01)


# n_lr=${#lr[@]}
# n_beta=${#beta[@]}
# n_bs=${#batch_size[@]}
n_hidden_dim=${#hidden_dim[@]}
n_lam=${#lam[@]}
n_ppo_epochs=${#ppo_epochs[@]}
n_beta_end=${#beta_end[@]}
n_combos=$((n_hidden_dim * n_lam * n_ppo_epochs * n_beta_end))

start=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS))
end=$((start + SLURM_NTASKS))
(( end > n_combos )) && end=$n_combos

mkdir -p logs
echo "task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}: combos ${start}..$((end - 1)) of ${n_combos}"

for (( c = start; c < end; c++ )); do
    i_hd=$((c / (n_lam * n_ppo_epochs * n_beta_end)))
    i_lam=$(((c / (n_ppo_epochs * n_beta_end)) % n_lam))
    i_pe=$(((c / n_beta_end) % n_ppo_epochs))
    i_be=$((c % n_beta_end))

    run_hd=${hidden_dim[$i_hd]}
    run_lam=${lam[$i_lam]}
    run_pe=${ppo_epochs[$i_pe]}
    run_be=${beta_end[$i_be]}
    max_iters=$((total_games / batch_size))
    name="hd${run_hd}_lam${run_lam}_pe${run_pe}_be${run_be}"
    echo "combo ${c}: ${name} (${max_iters} iters)"

    python -u train.py \
        --max-iters "$max_iters" \
        --lr "$lr" \
        --beta "$beta" \
        --batch-size "$batch_size" \
        --hidden-dim "$run_hd" \
        --lam "$run_lam" \
        --ppo-epochs "$run_pe" \
        --beta-end "$run_be" \
        > "logs/${SLURM_ARRAY_JOB_ID}_${name}.log" 2>&1 &
done

wait
