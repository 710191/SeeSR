#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=Test-RefT5-Scratch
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

# 4. Inference with the scratch checkpoint (train_referring_t5_scratch.sh): ControlNet was
# trained from scratch and UNet's image_attentions + the T5 projection were also trained, with
# the ORDINARY whole-image loss (no bbox masking) - this is the control run to compare against
# test_referring_t5_scratch_bboxloss.sh. seesr_model_path points at this run's own final
# unet/controlnet, not preset/models/seesr.
srun --gres=gpu:1 python3 test_referring.py \
  --seesr_model_path="/work/a28133781/results/SeeSR-Referring/referring_t5_scratch" \
  --pretrained_model_path="preset/models/stable-diffusion-2-base" \
  --ram_ft_path="preset/models/DAPE.pth" \
  --t5_proj_path="/work/a28133781/results/SeeSR-Referring/referring_t5_scratch/t5_text_proj.pt" \
  --refcoco_index=0 \
  --refcoco_split="testA" \
  --output_dir="/work/a28133781/results/SeeSR-Referring/referring_t5_scratch/test_referring_output" \
  --wan_repo_path="/home/a28133781/work/super_resolution/Wan2.2" \
  --wan_checkpoint_dir="models/Wan2.2" \
  --mixed_precision="fp16" \
  --num_inference_steps=50 \
  --seed=42
