#!/bin/bash
#SBATCH --account=MST114553
#SBATCH --job-name=SeeSR-RefT5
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

# 4. Train referring SeeSR with Wan2.2 T5 answer embedding.
# Only the T5->projection adapter is trained (see train_referring.py's --finetune_controlnet
# and --trainable_modules defaults): unet and controlnet both load the working seesr
# checkpoint and stay frozen, since the RAM/image branch and the SR backbone are untouched -
# only the text-conditioning source changed.
#
# --learning_rate/--checkpointing_steps/--max_train_steps below are tuned for a QUICK
# feasibility check (higher LR since the projection is freshly initialized, checkpoint
# every 50 steps, stop at 300) rather than a full run. Once the direction looks right,
# dial learning_rate back down (e.g. 5e-5-1e-4) and raise max_train_steps.
srun --gres=gpu:1 accelerate launch train_referring.py \
--pretrained_model_name_or_path="preset/models/stable-diffusion-2-base" \
--unet_model_name_or_path="preset/models/seesr" \
--controlnet_model_name_or_path="preset/models/seesr" \
--output_dir="/work/a28133781/results/SeeSR-Referring/referring_t5" \
--ram_ft_path="preset/models/DAPE.pth" \
--enable_xformers_memory_efficient_attention \
--mixed_precision="fp16" \
--resolution=512 \
--learning_rate=5e-4 \
--train_batch_size=2 \
--gradient_accumulation_steps=2 \
--dataloader_num_workers=0 \
--checkpointing_steps=50 \
--max_train_steps=300 \
--refcoco_root="/work/a28133781/datasets/RefCOCO" \
--refcoco_split="val" \
--wan_repo_path="/home/a28133781/work/super_resolution/Wan2.2" \
--wan_checkpoint_dir="models/Wan2.2" \
--t5_checkpoint="models_t5_umt5-xxl-enc-bf16.pth" \
--t5_tokenizer="google/umt5-xxl" \
--t5_text_len=512 \
--t5_dtype="bf16"
