#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=SeeSR-RefT5-Scratch
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
#SBATCH --time=10:00:00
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

# 4. Train referring SeeSR with Wan2.2 T5 answer embedding, controlnet FROM SCRATCH.
# Unlike train_referring_t5.sh (adapter-only: controlnet/unet frozen, loaded from the
# working seesr checkpoint), this run:
#   --train_from_scratch     -> controlnet is freshly initialized via ControlNetModel.from_unet(...),
#                                NOT loaded from preset/models/seesr's controlnet. It never saw
#                                CLIP+RAM-tag conditioning, so it has no old distribution to unlearn -
#                                it learns the T5-conditioned task from zero instead of adapting to it.
#   --finetune_controlnet    -> the (freshly-initialized) controlnet is actually trained, not frozen.
#   --trainable_modules image_attentions -> also unfreeze the unet's image-cross-attention blocks,
#                                matching train_seesr.py's original full-training default.
# unet itself still starts from preset/models/seesr (its non-image-attention weights, i.e. the base
# SD2 diffusion backbone, are not being retrained from scratch here - only the new conditioning path is).
#
# This is a much heavier run than the adapter-only version: full controlnet + partial unet backward
# and optimizer state, not just a 4-tensor projection, so each step is slower and checkpoints are back
# to full controlnet/unet size (~6GB each) since they're no longer frozen/skippable. learning_rate here
# matches train_seesr.py's original full-finetune value (5e-5) rather than the adapter run's 5e-4 -
# these are freshly-initialized conv/attention weights, not a tiny linear probe, so the high LR used for
# the projection-only run would likely be unstable here.
srun --gres=gpu:1 accelerate launch train_referring.py \
--pretrained_model_name_or_path="preset/models/stable-diffusion-2-base" \
--unet_model_name_or_path="preset/models/seesr" \
--train_from_scratch \
--finetune_controlnet \
--trainable_modules image_attentions \
--resume_from_checkpoint="latest" \
--output_dir="/work/a28133781/results/SeeSR-Referring/referring_t5_scratch" \
--ram_ft_path="preset/models/DAPE.pth" \
--enable_xformers_memory_efficient_attention \
--mixed_precision="fp16" \
--resolution=512 \
--learning_rate=5e-5 \
--train_batch_size=2 \
--gradient_accumulation_steps=2 \
--dataloader_num_workers=0 \
--checkpointing_steps=2000 \
--validation_steps=500 \
--max_train_steps=20000 \
--refcoco_root="/work/a28133781/datasets/RefCOCO" \
--refcoco_split="val" \
--wan_repo_path="/home/a28133781/work/super_resolution/Wan2.2" \
--wan_checkpoint_dir="models/Wan2.2" \
--t5_checkpoint="models_t5_umt5-xxl-enc-bf16.pth" \
--t5_tokenizer="google/umt5-xxl" \
--t5_text_len=512 \
--t5_dtype="bf16"
