import torch
import time


# 分配大量显存但不立即使用
def allocate_vram_but_idle():
    # 在GPU上分配大量张量（占用显存）
    large_tensor = torch.randn(40000, 10000).cuda()  # 约400MB显存
    # print(f"已分配显存: {large_tensor.element_size() * large_tensor.nelement() / 1024 ** 2:.2f}MB")

    # 让张量留在显存中但不进行任何计算




    while True:
        time.sleep(10)


def allocate_vram_with_exit(gpu_ids=[0, 1], size=10000, wait_minutes=60):
    """
    带时间退出条件的多GPU分配
    """
    tensors = []

    for gpu_id in gpu_ids:
        with torch.cuda.device(gpu_id):
            large_tensor = torch.randn(size, size).cuda()
            memory_mb = large_tensor.element_size() * large_tensor.nelement() / 1024 ** 2
            print(f"GPU {gpu_id}: 已分配显存 {memory_mb:.2f}MB")
            tensors.append(large_tensor)

    while True:
        time.sleep(10)

# 使用示例
# allocate_vram_with_exit(gpu_ids=[0, 1], size=10000, wait_minutes=60)

# allocate_vram_but_idle()


import torch
import time


def allocate_vram_custom_sizes(gpu_allocations):
    """
    为每个GPU指定不同的分配大小
    gpu_allocations: 字典 {gpu_id: tensor_size}
    """
    tensors = {}

    for gpu_id, size in gpu_allocations.items():
        if gpu_id < torch.cuda.device_count():
            with torch.cuda.device(gpu_id):
                large_tensor = torch.randn(size, size).cuda()
                memory_mb = large_tensor.element_size() * large_tensor.nelement() / 1024 ** 2

                print(f"GPU {gpu_id}: 分配了 {memory_mb:.2f}MB 显存 (大小: {size}x{size})")
                tensors[gpu_id] = large_tensor
        else:
            print(f"警告: GPU {gpu_id} 不存在")

    print("自定义分配完成，进入等待状态...")

    while True:
        time.sleep(10)

# 使用示例 - 为不同GPU分配不同大小的显存
gpu_allocations = {
    0: 70000,  # GPU0: 10000x10000    50000 : 9700M     47000 : 8600M    24600 ： 2500M
    # 1: 57000,  # GPU1: 8000x8000      44000 : 7600M     38000 : 5700M    70000 : 18000M
    # 2: 54000,  # GPU1: 8000x8000      44000 : 7600M      1000 : 300M     57000： 12600M
    # 2: 50000,  # GPU1: 8000x8000      43000 : 7300M     40000 : 6300M
}

allocate_vram_custom_sizes(gpu_allocations)

#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt  # 用于可视化
# # from mmseg.models.builder import MODELS, HEADS
# # from mmseg.losses import BaseLoss, cross_entropy, dice_loss
#
#
# # -------------------------- 1. 复用你的generate_gt_edge函数 --------------------------
# def generate_gt_edge(mask, canny_low=50, canny_high=150, dilate_kernel=3):
#     device = mask.device
#     B, C, H, W = mask.shape
#     gt_edge = torch.zeros_like(mask, dtype=torch.float32)
#
#     # 生成膨胀核
#     dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_kernel, dilate_kernel))
#
#     for i in range(B):
#         # mask转numpy（CPU计算）
#         single_mask = mask[i, 0].detach().cpu().numpy()  # [H,W]，0/1
#         single_mask = (single_mask * 255).astype(np.uint8)  # 转8位灰度图
#
#         # Canny边缘提取
#         canny_edge = cv2.Canny(single_mask, canny_low, canny_high)
#         canny_edge = (canny_edge > 0).astype(np.float32)  # 0/1二值图
#
#         # 形态学膨胀
#         dilated_edge = cv2.morphologyEx(canny_edge, cv2.MORPH_DILATE, dilate_kernel)
#
#         # 转回张量
#         gt_edge[i, 0] = torch.tensor(dilated_edge, device=device)
#
#     return gt_edge
#
#
# # -------------------------- 2. 核心：生成模拟GT mask（无需真实数据） --------------------------
# def create_simulation_gt_mask(batch_size=1, height=256, width=256, device='cpu'):
#     """
#     生成模拟的GT mask张量（画几个简单形状当前景，方便可视化）
#     返回：[B, 1, H, W]的张量，值为0（背景）或1（前景）
#     """
#     # 初始化全0背景
#     mask = torch.zeros((batch_size, 1, height, width), dtype=torch.float32, device=device)
#
#     # 为第1张mask画前景（可自定义形状：圆、矩形、三角形）
#     if batch_size >= 1:
#         single_mask = mask[0, 0]  # [H,W]
#
#         # 1. 画圆形（前景1）
#         center = (width // 4, height // 4)  # 圆心
#         radius = min(height, width) // 8  # 半径
#         y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device))
#         dist = torch.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
#         single_mask[dist <= radius] = 1.0  # 圆内设为前景
#
#         # 2. 画矩形（前景1）
#         rect_top_left = (width // 2, height // 2)  # 左上角坐标
#         rect_width = width // 6
#         rect_height = height // 6
#         single_mask[rect_top_left[1]:rect_top_left[1] + rect_height,
#         rect_top_left[0]:rect_top_left[0] + rect_width] = 1.0  # 矩形内设为前景
#
#     return mask

#
# # -------------------------- 3. 测试+可视化主流程 --------------------------
# if __name__ == "__main__":
#     # ① 配置测试参数
#     device = 'cpu'  # 测试用CPU更方便（无需GPU）
#     batch_size = 1  # 测试1张mask足够
#     img_size = 256  # 图像尺寸（256x256，可视化清晰）
#
#     # ② 生成模拟GT mask
#     sim_mask = create_simulation_gt_mask(
#         batch_size=batch_size,
#         height=img_size,
#         width=img_size,
#         device=device
#     )
#     print(f"模拟GT mask形状: {sim_mask.shape}")  # 输出：(1,1,256,256)
#
#     # ③ 调用generate_gt_edge生成增强边缘
#     # （参数可调整：低对比度用canny_low=20/canny_high=80；高对比度用50/150）
#     enhanced_edge = generate_gt_edge(
#         mask=sim_mask,
#         canny_low=30,  # 适中阈值，适合模拟数据
#         canny_high=100,
#         dilate_kernel=3  # 3x3核增强细边缘
#     )
#     print(f"增强边缘图形状: {enhanced_edge.shape}")  # 输出：(1,1,256,256)
#
#     # ④ 转为numpy数组（用于matplotlib可视化）
#     sim_mask_np = sim_mask[0, 0].detach().cpu().numpy()  # 原始mask：[256,256]
#     enhanced_edge_np = enhanced_edge[0, 0].detach().cpu().numpy()  # 增强边缘：[256,256]
#
#     # ⑤ 可视化对比（原始mask vs 增强边缘）
#     plt.figure(figsize=(10, 5))  # 画布大小
#
#     # 子图1：原始模拟GT mask
#     plt.subplot(1, 2, 1)
#     plt.imshow(sim_mask_np, cmap="gray")  # 灰度显示（0=黑背景，1=白前景）
#     plt.title("Simulation GT Mask\n(White=Foreground, Black=Background)")
#     plt.axis("off")  # 关闭坐标轴，更清晰
#
#     # 子图2：增强后的边缘图
#     plt.subplot(1, 2, 2)
#     plt.imshow(enhanced_edge_np, cmap="gray")  # 灰度显示（0=黑非边缘，1=白边缘）
#     plt.title("Enhanced Edge Result\n(White=Edge, Black=Non-Edge)")
#     plt.axis("off")
#
#     # 调整布局并显示
#     plt.tight_layout()
#     plt.show()

    # （可选）保存结果到本地
    # cv2.imwrite("simulation_gt_mask.png", sim_mask_np * 255)  # 0→0，1→255
    # cv2.imwrite("enhanced_edge_result.png", enhanced_edge_np * 255)
    # print("结果已保存：simulation_gt_mask.png 和 enhanced_edge_result.png")