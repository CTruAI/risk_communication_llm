#!/bin/bash
#SBATCH --job-name=json_str_array
#SBATCH --output=logs/json_str_array_%A_%a.out
#SBATCH --error=logs/json_str_array_%A_%a.err
#SBATCH --array=1-10                     # 10 parallel seeds
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=400G
#SBATCH --account=

# Environment

module load StdEnv/2023
module load python-build-bundle/2023b
module load cuda
module load opencv
module load arrow

source /home/...
cd /home/...

# Seed Setting.
SEED=$((1000 + SLURM_ARRAY_TASK_ID)) #1001–1010

#SEED=1001

# Loop through 10 temperatures

for t_index in {0..9}; do
  TEMPERATURE=$(python -c "print(round($t_index * 0.1, 2))")  # 0.0 → 0.9

  echo "=========================================="
  echo "Starting Run $SLURM_ARRAY_TASK_ID | Seed=$SEED | Temp=$TEMPERATURE"
  echo "=========================================="

  python rebatch_json_iteration.py \
      --model Qwen3-32B \
      --seed $SEED \
      --temperature $TEMPERATURE

  echo "Finished Run $SLURM_ARRAY_TASK_ID | Temp=$TEMPERATURE"
  echo ""
done
