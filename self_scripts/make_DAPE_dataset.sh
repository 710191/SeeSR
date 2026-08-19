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
srun python utils_data/make_paired_data_DAPE.py \
--gt_path /work/a28133781/datasets/DIV2K_train_HR/ \
--save_dir /work/a28133781/datasets/SeeSR/train_datasets/training_for_dape \
--epoch 1