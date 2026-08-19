import cv2
import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

# 1. 設定裝置與選擇模型權重類型
device = "cuda" if torch.cuda.is_available() else "cpu"
model_type = "vit_h"  # 可改為 vit_b 或 vit_l
checkpoint_path = "preset/models/sam_vit_h_4b8939.pth"  # 請換成你的權重檔路徑

print("=> 正在載入 SAM 模型...")
sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
sam.to(device=device)

# 2. 初始化自動遮罩生成器
mask_generator = SamAutomaticMaskGenerator(sam)

# 3. 讀取測試圖片
image_path = "path_to_your_test_image.jpg"
image_bgr = cv2.imread(image_path)
if image_bgr is None:
    raise FileNotFoundError(f"找不到圖片: {image_path}")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

print("=> 正在使用 SAM 進行自動切圖與生成 Mask...")
masks = mask_generator.generate(image_rgb)

print(f"=> 成功！總共切出了 {len(masks)} 個物件遮罩。")

# 4. 視覺化：將最大物件的 Mask 疊加到原圖上並存檔
if len(masks) > 0:
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    first_mask = sorted_masks[0]['segmentation']  # (H, W) 的布林陣列

    overlay = image_rgb.copy()
    overlay[first_mask] = [255, 0, 0]  # 將遮罩區域塗上紅色
    
    alpha = 0.5
    result = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)
    
    output_path = "sam_test_result.jpg"
    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f"=> 已將最大物件的 Mask 視覺化結果存至: {output_path}")