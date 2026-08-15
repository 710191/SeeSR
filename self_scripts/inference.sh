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
srun --gres=gpu:1 env CUDA_LAUNCH_BLOCKING=1 python test_seesr.py \
--pretrained_model_path preset/models/stable-diffusion-2-base \
--prompt '' \
--seesr_model_path preset/models/seesr \
--ram_ft_path preset/models/DAPE.pth \
--image_path preset/datasets/test_datasets \
--output_dir preset/datasets/output \
--start_point lr \
--num_inference_steps 50 \
--guidance_scale 5.5 \
--process_size 512 \
--save_prompts