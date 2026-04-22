import torch
import torch.nn as nn
from moge.model.v2 import MoGeModel
import os

# 1. 加载模型
ckpt_path = "model.pt"
if not os.path.exists(ckpt_path):
    print(f"错误：找不到权重文件 {ckpt_path}")
    exit()

model = MoGeModel.from_pretrained(ckpt_path)
model.eval()

# 2. 定义增强版 Hook，记录层级名称和维度
def hook_fn(module, input, output):
    name = getattr(module, '_full_name', 'Unknown')
    if isinstance(output, torch.Tensor):
        print(f"层: {name:40} | 维度: {list(output.shape)}")
    elif isinstance(output, (list, tuple)):
        # 处理多输出层（如 Transformer Block）
        shapes = [list(o.shape) if isinstance(o, torch.Tensor) else "None" for o in output]
        print(f"层: {name:40} | 维度列表: {shapes}")

# 3. 注册 Hook
for name, layer in model.named_modules():
    layer._full_name = name # 把名字存进模块里方便读取
    layer.register_forward_hook(hook_fn)

# 4. 执行推理获取“真身”维度
print(f"{'='*20} 开始捕捉 518x518 维度 {'='*20}")
with torch.no_grad():
    # 模拟 518x518 输入
    dummy_image = torch.randn(1, 3, 518, 518)
    # num_tokens 传一个包含 0 的 Tensor
    dummy_tokens = torch.tensor([0], dtype=torch.int64)
    
    # 在 model(dummy_image, dummy_tokens) 之前
    print(f"输入图像形状: {dummy_image.shape}") # 必须是 [1, 3, 518, 518]
    print(f"输入 Token 形状: {dummy_tokens.shape}") # 必须是 [1]

    # 检查 token_rows 计算逻辑
    token_rows = dummy_image.shape[-2] // 14
    print(f"PC端计算出的 token_rows: {token_rows}") # 这里必须打印出 37
    
    try:
        model(dummy_image, dummy_tokens)
    except Exception as e:
        print(f"推理出错: {e}")

print(f"{'='*20} 捕捉完成 {'='*20}")
