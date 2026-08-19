#!/bin/bash
#SBATCH --account=MST113097
#SBATCH --job-name=FSRST
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=1
#SBATCH --time=2:00:00
#SBATCH --output=log/job-%j.out
#SBATCH --error=log/job-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=a28133781@gmail.com

# 1. 載入 conda 設定
source $(conda info --base)/etc/profile.d/conda.sh

# 2. 啟用你的 roma 環境
conda activate Real-ISR

# 3. 進入正確的工作目錄
cd /home/a28133781/work/super_resolution/SeeSR/

# 4. 執行程式 (修正過路徑)
srun --gres=gpu:1 accelerate launch train_seesr.py \
--pretrained_model_name_or_path="preset/models/stable-diffusion-2-base" \
--unet_model_name_or_path="preset/models/seesr" \
--output_dir="./experience/seesr" \
--root_folders 'preset/datasets/train_datasets/training_for_seesr' \
--ram_ft_path 'preset/models/DAPE.pth' \
--enable_xformers_memory_efficient_attention \
--mixed_precision="fp16" \
--resolution=512 \
--learning_rate=5e-5 \
--train_batch_size=2 \
--gradient_accumulation_steps=2 \
--null_text_ratio=0.5 \
--dataloader_num_workers=0 \
--checkpointing_steps=500 \
--max_train_steps=3000