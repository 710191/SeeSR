#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=Test-RefT5
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=log/job-%j.out
#SBATCH --error=log/job-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=a28133781@gmail.com

# 1. Load conda
source $(conda info --base)/etc/profile.d/conda.sh

# 2. Activate environment
conda activate Real-ISR

# 3. Move to project root
cd /home/a28133781/work/super_resolution/SeeSR/

# 4. Inference with the adapter-only checkpoint (train_referring_t5.sh): ControlNet/UNet are
# frozen and unchanged from preset/models/seesr, only the T5 projection was trained.
srun --gres=gpu:1 python3 test_referring.py \
  --seesr_model_path="preset/models/seesr" \
  --pretrained_model_path="preset/models/stable-diffusion-2-base" \
  --ram_ft_path="preset/models/DAPE.pth" \
  --t5_proj_path="/work/a28133781/results/SeeSR-Referring/referring_t5/t5_text_proj.pt" \
  --refcoco_index=0 \
  --refcoco_split="testA" \
  --output_dir="/work/a28133781/results/SeeSR-Referring/referring_t5/test_referring_output" \
  --wan_repo_path="/home/a28133781/work/super_resolution/Wan2.2" \
  --wan_checkpoint_dir="models/Wan2.2" \
  --mixed_precision="fp16" \
  --num_inference_steps=50 \
  --seed=42
