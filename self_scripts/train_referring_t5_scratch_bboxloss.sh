#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=SeeSR-RefT5-ScratchBox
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

# 4. Identical to train_referring_t5_scratch.sh (controlnet freshly initialized via
# ControlNetModel.from_unet(...), NOT loaded from preset/models/seesr's controlnet - so it never
# saw CLIP+RAM-tag conditioning and has nothing to "cheat" from; controlnet + unet's image_attentions
# both actually trained), plus one change:
#   --use_bbox_loss_mask -> the diffusion loss only counts pixels inside RefCOCO's bbox for that
#                            expression. Rationale: the answer text only describes what's inside the
#                            box, so supervising the whole image with that same text conditioning may
#                            be asking the model to explain background content the text says nothing
#                            about. Restricting the loss to the box lets the model learn a cleaner
#                            text->target mapping without that mismatch.
# unet's non-image-attention weights (the base SD2 diffusion backbone) still start from
# preset/models/seesr, same as train_referring_t5_scratch.sh - only the new conditioning path
# (controlnet + image_attentions) is trained from scratch.
#
# Same output-scale settings as train_referring_t5_scratch.sh (10000 steps, checkpoint every 500,
# lr=5e-5) so the two runs are directly comparable - this is meant to be an A/B pair against the
# completed referring_t5_scratch run (same everything, just without --use_bbox_loss_mask).
srun --gres=gpu:1 accelerate launch train_referring.py \
--pretrained_model_name_or_path="preset/models/stable-diffusion-2-base" \
--unet_model_name_or_path="preset/models/seesr" \
--train_from_scratch \
--finetune_controlnet \
--trainable_modules image_attentions \
--use_bbox_loss_mask \
--resume_from_checkpoint="latest" \
--output_dir="/work/a28133781/results/SeeSR-Referring/referring_t5_scratch_bboxloss" \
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
