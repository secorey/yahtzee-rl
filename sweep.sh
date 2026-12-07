#!/bin/bash

#SBATCH -N 1
#SBATCH -n 6
#SBATCH --mem-per-cpu=2G
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=mit_amf_advanced_gpu
#SBATCH -G l40s:1
#SBATCH --array=0-4
#SBATCH -o logs/sweep_%A_%a.out

# Stage 1
total_games=2560000 # fixed game budget per run: max_iters = total_games / batch_size (256 -> 10000 iters)
lr=(0.0003 0.001 0.002)
beta=(0.03 0.08 0.15)
batch_size=(256 512 1024)

# Stage 2
lam=(0.9 0.95 0.98)
hidden_dim=(256 512)
ppo_epochs=(4 8)
beta_end=(0 0.01)

# Stage 1 sweep:
n_lr=${#lr[@]}
n_beta=${#beta[@]}
n_bs=${#batch_size[@]}
n_combos=$((n_lr * n_beta * n_bs))

start=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS))
end=$((start + SLURM_NTASKS))
(( end > n_combos )) && end=$n_combos

mkdir -p logs
echo "task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}: combos ${start}..$((end - 1)) of ${n_combos}"

for (( c = start; c < end; c++ )); do
    i_lr=$((c / (n_beta * n_bs)))
    i_beta=$(((c / n_bs) % n_beta))
    i_bs=$((c % n_bs))

    run_lr=${lr[$i_lr]}
    run_beta=${beta[$i_beta]}
    run_bs=${batch_size[$i_bs]}
    max_iters=$((total_games / run_bs))
    name="lr${run_lr}_beta${run_beta}_bs${run_bs}"
    echo "combo ${c}: ${name} (${max_iters} iters)"

    python train.py \
        --max-iters "$max_iters" \
        --lr "$run_lr" \
        --beta "$run_beta" \
        --batch-size "$run_bs" \
        > "logs/${SLURM_ARRAY_JOB_ID}_${name}.log" 2>&1 &
done

wait
