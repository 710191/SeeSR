#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=SeeSR-RefT5-Oracle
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

# 4. Oracle strict-selective-mode sanity check (see the referring-SR discussion this comes from):
# same adapter-only setup as train_referring_t5.sh (unet/controlnet frozen, loaded from the working
# seesr checkpoint; only the T5->projection adapter trains), plus:
#   --use_bbox_loss_mask -> the diffusion loss only counts pixels inside RefCOCO's human-annotated
#                            bbox for that expression. The box is NOT predicted by any model here -
#                            it's the dataset's ground-truth answer to "where does this expression
#                            point", used as a stand-in for a perfect grounder so we can cheaply test
#                            whether concentrating the training signal on the referred region does
#                            anything useful, before investing in training a real text->box grounder.
# Pixels outside the box get no training signal - the idea is that at composition/inference time
# they'd just be replaced by a bicubic upsample of the LQ input, not reconstructed by the model.
# Same quick-check scale as train_referring_t5.sh (higher LR since the projection is freshly
# initialized, checkpoint every 50 steps, stop at 300) - this is a feasibility check, not a full run.
srun --gres=gpu:1 accelerate launch train_referring.py \
--pretrained_model_name_or_path="preset/models/stable-diffusion-2-base" \
--unet_model_name_or_path="preset/models/seesr" \
--controlnet_model_name_or_path="preset/models/seesr" \
--use_bbox_loss_mask \
--resume_from_checkpoint="latest" \
--output_dir="/work/a28133781/results/SeeSR-Referring/referring_t5_oracle" \
--ram_ft_path="preset/models/DAPE.pth" \
--enable_xformers_memory_efficient_attention \
--mixed_precision="fp16" \
--resolution=512 \
--learning_rate=5e-4 \
--train_batch_size=2 \
--gradient_accumulation_steps=2 \
--dataloader_num_workers=0 \
--checkpointing_steps=500 \
--max_train_steps=10000 \
--refcoco_root="/work/a28133781/datasets/RefCOCO" \
--refcoco_split="val" \
--wan_repo_path="/home/a28133781/work/super_resolution/Wan2.2" \
--wan_checkpoint_dir="models/Wan2.2" \
--t5_checkpoint="models_t5_umt5-xxl-enc-bf16.pth" \
--t5_tokenizer="google/umt5-xxl" \
--t5_text_len=512 \
--t5_dtype="bf16"
