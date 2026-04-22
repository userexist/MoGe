import onnxruntime as ort
import numpy as np
import cv2
import os

# 1. 设置路径
model_path = "moge_518_static.onnx"
image_path = "1.JPEG"
output_dir = "onnx_outputs"
os.makedirs(output_dir, exist_ok=True)

try:
    # 2. 加载模型
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print(f"✅ 模型加载成功，输入节点: {input_name}")

    # 3. 预处理 1.JPEG (必须与模型导出时的逻辑严格对应)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"找不到文件: {image_path}")
    
    # 缩放到模型要求的 518x518
    img_resized = cv2.resize(img, (518, 518), interpolation=cv2.INTER_LINEAR)
    # BGR 转 RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    # 归一化到 [0, 1] (MoGe 模型的标准输入)
    img_data = img_rgb.astype(np.float32) / 255.0
    # HWC 转 CHW 并增加 Batch 维度
    img_data = np.transpose(img_data, (2, 0, 1))
    img_data = np.expand_dims(img_data, axis=0)

    # 4. 推理
    print(f"正在对 {image_path} 进行推理...")
    outputs = session.run(None, {input_name: img_data})

    # 5. 保存结果为 BIN
    output_info = session.get_outputs()
    for i, out_data in enumerate(outputs):
        node_name = output_info[i].name.replace("/", "_") # 避免文件名包含非法字符
        save_path = os.path.join(output_dir, f"{node_name}.bin")
        
        # 将数据转为 C-style 连续内存并保存
        out_data.tofile(save_path)
        print(f"已保存输出: {node_name} | 维度: {out_data.shape} -> {save_path}")

    print("\n--- 所有输出已保存至 onnx_outputs 文件夹 ---")
    print("提示：对比时请确认联咏仿真器输出的端点与上述节点名称一致。")

except Exception as e:
    print(f"❌ 运行失败: {e}")
