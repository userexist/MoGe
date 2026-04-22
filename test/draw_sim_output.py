import numpy as np
import cv2
import matplotlib.pyplot as plt

def visualize_moge_outputs(output_dir="sim_out_float"):
    # 1. 读取数据 (根据你之前的推理结果维度)
    # points: (1, 518, 518, 3) -> 这里的第3维通常是 (X, Y, Z)
    points = np.fromfile(f"{output_dir}/Concat_points_Y.bin", dtype=np.float32).reshape(518, 518, 3)
    # normal: (1, 518, 518, 3)
    normal = np.fromfile(f"{output_dir}/Div_normal_Y.bin", dtype=np.float32).reshape(518, 518, 3)
    # mask: (1, 518, 518)
    mask = np.fromfile(f"{output_dir}/Sigmoid_mask_Y.bin", dtype=np.float32).reshape(518, 518)

    # 2. 处理深度图 (取 points 的 Z 轴)
    # 假设 Z 轴代表深度，将其映射到 0-255 用于显示
    depth = points[:, :, 2]
    depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)

    # 3. 处理法向量
    # 法向量范围是 [-1, 1]，映射到 [0, 1] 以便显示
    normal_vis = (normal + 1.0) / 2.0
    normal_vis = (normal_vis * 255).astype(np.uint8)

    # 4. 处理掩码
    mask_vis = (mask * 255).astype(np.uint8)

    # 5. 绘图
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title("Depth (from Points Z)")
    plt.imshow(depth_color)
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Normals")
    plt.imshow(normal_vis)
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Mask")
    plt.imshow(mask_vis, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("moge_result_vis_sim.png")
    plt.show()
    print("✅ 可视化结果已保存至 moge_result_vis_sim.png")

if __name__ == "__main__":
    visualize_moge_outputs()
