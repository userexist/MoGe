import torch
import os
import sys

# 关键：必须在导入 torch 之后或最顶部设置，尝试关闭新版导出器
os.environ["TORCH_ONNX_FALLBACK_TO_LEGACY"] = "1"

from moge.model.v2 import MoGeModel

def export_onnx():
    ckpt_path = "model.pt" 
    output_path = "moge_518_static.onnx"

    print("正在加载模型...")
    model = MoGeModel.from_pretrained(ckpt_path)
    model.eval()

    # 开启兼容模式
    for m in model.modules():
        if hasattr(m, 'onnx_compatible_mode'):
            m.onnx_compatible_mode = True

    dummy_image = torch.randn(1, 3, 518, 518)
    dummy_tokens = torch.tensor([0], dtype=torch.int64) 

    print("开始导出 ONNX (直接使用 Legacy 模式)...")
    
    with torch.no_grad():
        # 💡 这里不使用 traced_model，直接用 model
        torch.onnx.export(
            model, 
            (dummy_image, dummy_tokens),
            output_path,
            export_params=True,
            opset_version=15,      # 如果 11 报版本过低，可尝试 13 或 15
            do_constant_folding=True,
            input_names=['image', 'num_tokens'],
            output_names=['points', 'normal', 'mask', 'metric_scale'],
            dynamic_axes=None,
            # 💡 针对 PyTorch 2.x 的关键参数：强制不走新版 Dynamo 路径
            # 如果你的版本支持，加入以下参数：
            dynamo=False 
        )
    print(f"✅ 导出成功: {output_path}")

if __name__ == "__main__":
    export_onnx()
