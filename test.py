import torch

print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())
print("當前 GPU 裝置:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "無")

# 測試最基礎的 cudnn 卷積初始化
try:
    x = torch.randn(1, 3, 64, 64, device='cuda')
    conv = torch.nn.Conv2d(3, 3, 3).cuda()
    out = conv(x)
    print("cuDNN 基本卷積測試：成功！")
except Exception as e:
    print("cuDNN 基本卷積測試：失敗！錯誤訊息如下：")
    print(e)