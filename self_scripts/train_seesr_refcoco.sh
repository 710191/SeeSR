#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=SeeSR-RefCOCO-FT
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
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

# 4. Fine-tune the ORIGINAL SeeSR recipe (same loss, same RAM-tag -> CLIP conditioning as
# train_SeeSR.sh) on RefCOCO images, starting from the official seesr checkpoint (not a fresh
# controlnet like train_SeeSR.sh does the first time) to try to reduce the aliasing seen at
# inference. Not related to the T5-referring experiments (train_referring.py) at all. Quick
# fine-tune scale: 1000 steps, checkpoint+validation every 200.
srun --gres=gpu:1 accelerate launch train_seesr_refcoco.py \
--pretrained_model_name_or_path="preset/models/stable-diffusion-2-base" \
--unet_model_name_or_path="preset/models/seesr" \
--controlnet_model_name_or_path="preset/models/seesr" \
--resume_from_checkpoint="latest" \
--output_dir="/work/a28133781/results/SeeSR-RefCOCO-Finetune" \
--ram_ft_path="preset/models/DAPE.pth" \
--enable_xformers_memory_efficient_attention \
--mixed_precision="fp16" \
--resolution=512 \
--learning_rate=5e-5 \
--train_batch_size=2 \
--gradient_accumulation_steps=2 \
--null_text_ratio=0.5 \
--dataloader_num_workers=0 \
--checkpointing_steps=200 \
--max_train_steps=1000 \
--refcoco_root="/work/a28133781/datasets/RefCOCO" \
--refcoco_split="val"
