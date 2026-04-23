## MoGe-2 联咏 (Novatek) NT98692 部署指南

本仓库包含针对联咏 NN30 (NT98692/690) 系列芯片优化后的 MoGe-2 源码。主要解决了原生代码在静态 ONNX 导出过程中出现的维度冲突、动态算子无法折叠以及 linspace 兼容性问题。

### 1. 核心改动说明 (Hardcode Patches)

为了适配静态 NPU 编译器，源码进行了以下关键硬编码修改：
    - 维度锁定 (moge/model/v2.py): base_h 和 base_w 不再依赖运行时的动态 num_tokens，而是直接由输入分辨率和 ViT-S/14 的 patch size=14 推导得到。518 模式下为 518 // 14 = 37，384 模式下为 384 // 14 = 27。这里的 37/27 不是经验值，而是 token 网格高度/宽度。
    - 插值修复 (moge/model/modules.py): 在 DINOv2Encoder 中，将 F.interpolate 的输出尺寸硬编码为固定值（如 518），防止 Tracing 时产生 0 维度。
    - 算子兼容 (moge/utils/geometry_torch.py): 修复了 torch.linspace 在 Tracing 模式下无法接收 Tensor 作为 steps 参数的问题，通过 int(width.item()) 强制转换为原生整数。
    - 输出对齐 (moge/model/v2.py): 将模型最后的 dict 输出改为 tuple 输出，以绕过 torch.jit.trace 的容器限制并符合 ONNX 规范。
    - num_tokens 静态化 (moge/model/v2.py, moge/model/modules.py): 原始模型中 num_tokens 用于推导基础 token 网格；当前静态导出分支中，这段逻辑已被注释，编码器内部也会再次按 image.shape // 14 重算 token_rows/token_cols。因此导出图实际只依赖 image，ONNX 中未被使用的 num_tokens 输入会被自动裁掉。

### 2. 环境准备

建议使用 Python 3.10 和 PyTorch 2.x 环境。

```bash
# 创建conda环境
conda create -n moge_export python=3.10 -y
conda activate moge_export
# 克隆本分支
git clone git@github.com:userexist/MoGe.git
cd MoGe
# 安装基础依赖
pip install torch torchvision onnx onnxruntime onnx-simplifier onnxscript opencv-python matplotlib scipy timm -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -r requirements.txt
```

### 3. pt下载地址

- huggingface
https://huggingface.co/Ruicheng/moge-2-vits-normal/blob/main/model.pt

- 百度网盘
https://pan.baidu.com/s/1WWR5y0a4nTtcQi3RXMCNsg?pwd=sjj9

### 4. 导出静态 ONNX 步骤

- 第一步：设置分辨率
  确保 moge/model/v2.py 中的 base_h/w 与你的目标分辨率匹配：
  518x518: base_h = 37
  384x384: base_h = 27

  说明：
  - 这里的计算公式是 `base_h = img_h // 14`、`base_w = img_w // 14`，因为当前主干是 DINOv2 ViT-S/14，patch size 固定为 14。
  - 对于 518x518 输入，基础 token 网格为 37 x 37，因此实际生效的 token 数是 1369。
  - 对于 384x384 输入，基础 token 网格为 27 x 27，因此实际生效的 token 数是 729。
  - 由于 384 不能被 14 整除，384 模式下 backbone 实际编码前会先重采样到 378x378，再在输出端插值回 384x384；因此 384 模式不会直接报错，但会引入一次额外缩放。
  - 如果下游接口没有强制要求输入输出必须是 384x384，那么更建议直接使用 378x378。这样对应的 token 网格仍然是 27 x 27，但可以避免 `384 -> 378 -> backbone -> 384` 这一轮额外 resize，静态图也更干净。
  - 如果这里与导出时的 dummy_image 尺寸不一致，就会导致 token 数量、位置编码和后续 feature reshape 对不齐。

- 第二步：执行导出脚本
  使用 Legacy Tracing 模式导出，这是目前联咏编译器支持最稳的方式。
  
  ```bash
  # 强制开启旧版导出模式，绕过新版 Dynamo 引擎的逻辑冲突
  export TORCH_ONNX_LEGACY=1
  python export_onnx.py
  ```

- 第三步：ONNX 优化 (可选)
  使用 onnxsim 进一步清理冗余节点：
  
  ```bash
  onnxsim moge_518_static.onnx moge_518_final.onnx --input-shape "image:1,3,518,518"
  ```

### 5. 联咏编译指令参考

将导出的 moge_518_static.onnx 放入联咏开发环境，使用以下指令进行量化与编译。由于模型较大，建议开启 tiling 并设置足够的 tcm-size。

```bash
./compiler.V30 \
    --config-dir /your/config/path \
    --pattern-name . \
    --chip 690 \
    --use-onnx \
    --bit-mode 1 \
    --op-mode 6 \
    --tcm-size 4 \
    --use-tiling 2
```

### 6. 性能参考 (8-bit Quantized)

| 分辨率     | 推理耗时 (ms)   | 带宽需求 (MB)   | 备注          |
| ------- | ----------- | ----------- | ----------- |
| 518x518 | ~515 ms     | ~1928 MB    | 精度最高，但负载极重  |
| 384x384 | ~260 ms (估) | ~950 MB (估) | 推荐分辨率，兼顾实时性 |

### 7. 对比测试

把导出的 moge_518_static.onnx 放到 test 目录下，确保仿真和onnx推理使用的是同一张图片。

- pc端onnx推理步骤
  
  ```bash
  # onnx推理
  python run_onnx.py
  # 绘制输出结果
  python draw_output.py
  ```

- 8bit模型仿真步骤
  
  1. 执行仿真命令
     
     ```bash
     ./simulator.V30 --config-dir /your/config/path --pattern-name . --chip 690
     ```
  2. 把输出结果 output\debug\sim_layer_1.JPEG\float 文件夹下的文件拷贝到 test 下的 sim_out_float 文件夹下
  3. 执行脚本绘制仿真结果
     
     ```bash
     python draw_sim_output.py
     ```

- 输入图片
  ![测试图片](test/1.JPEG)

- pc端onnx推理结果
  ![pc端onnx推理结果图片](test/moge_result_vis.png)

- 8bit模型仿真结果
  ![8bit模型仿真结果图片](test/moge_result_vis_sim.png)

### 8. 常见问题 (FAQ)

- 为什么 Netron 显示 unk__xxx？
  说明该维度是动态的。经过本仓库源码导出的模型，绝大部分 unk 应已消失，输入应显示为实心的 [1, 3, 518, 518]。

- 报错 Incompatible dimensions?
  请检查 v2.py 中的 base_h 是否与导出时的 dummy_image 尺寸匹配。如果不匹配，会导致 Token 数量和位置编码对不齐。

- 为什么 518 模式下是 37？
  因为当前主干是 ViT-S/14，patch size=14，token 网格直接按输入分辨率整除 patch size 计算。518 // 14 = 37，所以 518x518 输入对应的基础 token 网格是 37 x 37，而不是任意手工挑选的常量。

- 为什么静态导出的 ONNX 里没有 num_tokens 输入？
  因为当前静态导出分支里，num_tokens 已经不再参与实际计算。v2.py 中原本依据 num_tokens 推导 base_h/base_w 的逻辑已被注释，当前实现改为直接使用 image.shape 计算 `base_h = img_h // 14`、`base_w = img_w // 14`；同时编码器内部也会再次按 `image.shape[-2] // 14` 和 `image.shape[-1] // 14` 重算 token_rows/token_cols。结果就是整张计算图只依赖 image，不依赖 num_tokens，导出 ONNX 时这个未使用输入会被自动删除。这是静态编译需要的结果，不是导出失败。

归档日期: 2026-04-22
适配目标: Novatek NN30 Toolchain
