#!/usr/bin/env python3
"""
GPU 显存占用器

支持三种检测范围：
1. --gpu_ids 3
   只检测 GPU 3

2. --gpu_ids 2,3,5
   只检测 GPU 2、3、5

3. --gpu_ids all
   检测所有 GPU

支持两种占用模式：
1. ratio 模式：
   显存使用率低于阈值后，按总显存比例占用

2. memory 模式：
   已用显存低于指定 GB 后，占用固定 GB 显存

一旦发现某张 GPU 符合条件：
- 立刻占用这张 GPU
- 不再继续检测其他 GPU
- 程序进入等待
- 按 Ctrl+C 退出并释放显存
"""

import time
import argparse
import sys
try:
    import nvidia_smi
    nvidia_smi.nvmlInit()
    _nvml_handle = nvidia_smi
except ImportError:
    try:
        import pynvml
        pynvml.nvmlInit()
        _nvml_handle = pynvml
        print(
            "警告：建议安装 nvidia-ml-py：pip install nvidia-ml-py",
            file=sys.stderr
        )
    except ImportError:
        raise ImportError("需要安装 nvidia-ml-py 或 pynvml")
import torch

GB = 1024 ** 3

def parse_args():
    parser = argparse.ArgumentParser(description="GPU 显存占用器")
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default="3",
        help=(
            "要检测的 GPU 编号。"
            "例如：3 表示只检测 GPU 3；"
            "2,3,5 表示检测 GPU 2、3、5；"
            "all 表示检测所有 GPU。默认 3"
        )
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["ratio", "memory"],
        default="ratio",
        help="运行模式：ratio=按比例判断和占用，memory=按实际显存 GB 判断和占用"
    )

    parser.add_argument(
        "--threshold_ratio",
        type=float,
        default=0.6,
        help="ratio 模式下的显存使用率阈值，默认 0.6，即 60%%"
    )

    parser.add_argument(
        "--target_ratio",
        type=float,
        default=0.5,
        help="ratio 模式下的目标占用比例，默认 0.5，即占用总显存 50%%"
    )

    parser.add_argument(
        "--threshold_gb",
        type=float,
        default=20.0,
        help="memory 模式下的已用显存阈值，单位 GB，默认 20GB"
    )

    parser.add_argument(
        "--target_gb",
        type=float,
        default=30.0,
        help="memory 模式下要占用的显存大小，单位 GB，默认 30GB"
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="检查间隔，单位秒，默认 10 秒"
    )

    parser.add_argument(
        "--prefer",
        type=str,
        choices=["order", "lowest_used", "most_free"],
        default="order",
        help=(
            "多张卡都符合条件时的选择策略："
            "order=按 --gpu_ids 顺序选择第一张；"
            "lowest_used=选择已用显存最少的；"
            "most_free=选择空闲显存最多的。默认 order"
        )
    )

    return parser.parse_args()


def validate_args(args):
    if not 0 < args.threshold_ratio <= 1:
        print("错误：--threshold_ratio 必须在 0 到 1 之间", file=sys.stderr)
        sys.exit(1)

    if not 0 < args.target_ratio <= 1:
        print("错误：--target_ratio 必须在 0 到 1 之间", file=sys.stderr)
        sys.exit(1)

    if args.threshold_gb < 0:
        print("错误：--threshold_gb 不能小于 0", file=sys.stderr)
        sys.exit(1)

    if args.target_gb <= 0:
        print("错误：--target_gb 必须大于 0", file=sys.stderr)
        sys.exit(1)

    if args.interval <= 0:
        print("错误：--interval 必须大于 0", file=sys.stderr)
        sys.exit(1)


def get_device_count():
    return _nvml_handle.nvmlDeviceGetCount()


def get_memory_info(device_index):
    handle = _nvml_handle.nvmlDeviceGetHandleByIndex(device_index)
    return _nvml_handle.nvmlDeviceGetMemoryInfo(handle)


def parse_gpu_ids(gpu_ids_str, device_count):
    """
    解析 --gpu_ids 参数。

    支持：
    --gpu_ids all
    --gpu_ids 3
    --gpu_ids 2,3,5
    """
    gpu_ids_str = gpu_ids_str.strip().lower()

    if gpu_ids_str == "all":
        return list(range(device_count))

    try:
        gpu_ids = [
            int(x.strip())
            for x in gpu_ids_str.split(",")
            if x.strip() != ""
        ]
    except ValueError:
        print(
            "错误：--gpu_ids 格式不正确，应为 all、单个数字，或逗号分隔的数字，例如 2,3,5",
            file=sys.stderr
        )
        sys.exit(1)

    if len(gpu_ids) == 0:
        print("错误：--gpu_ids 不能为空", file=sys.stderr)
        sys.exit(1)

    # 去重但保留顺序
    unique_gpu_ids = []
    for gpu_id in gpu_ids:
        if gpu_id not in unique_gpu_ids:
            unique_gpu_ids.append(gpu_id)

    for gpu_id in unique_gpu_ids:
        if gpu_id < 0 or gpu_id >= device_count:
            print(
                f"错误：GPU {gpu_id} 不存在，当前机器只有 {device_count} 张 GPU，"
                f"合法编号为 0 到 {device_count - 1}",
                file=sys.stderr
            )
            sys.exit(1)

    return unique_gpu_ids


def print_gpu_status(device_index):
    info = get_memory_info(device_index)

    used_gb = info.used / GB
    total_gb = info.total / GB
    free_gb = info.free / GB
    usage_ratio = info.used / info.total

    print(
        f"GPU {device_index}: "
        f"已用 {used_gb:.2f} GB / 总计 {total_gb:.2f} GB，"
        f"空闲 {free_gb:.2f} GB，"
        f"使用率 {usage_ratio * 100:.1f}%"
    )

    return info


def is_gpu_qualified(info, args):
    """
    判断某张 GPU 是否满足占用条件。
    """
    if args.mode == "ratio":
        usage_ratio = info.used / info.total
        return usage_ratio < args.threshold_ratio

    elif args.mode == "memory":
        used_gb = info.used / GB
        return used_gb < args.threshold_gb

    else:
        raise ValueError(f"未知模式：{args.mode}")


def get_target_bytes(info, args):
    """
    根据模式计算要占用的显存大小，单位字节。
    """
    if args.mode == "ratio":
        return int(info.total * args.target_ratio)

    elif args.mode == "memory":
        return int(args.target_gb * GB)

    else:
        raise ValueError(f"未知模式：{args.mode}")


def allocate_memory_by_bytes(device_index, target_bytes):
    """
    在指定 GPU 上分配 target_bytes 字节显存。
    """
    num_elements = target_bytes // 4

    try:
        print(
            f"准备在 GPU {device_index} 上分配 "
            f"{target_bytes / GB:.2f} GB 显存..."
        )

        tensor = torch.zeros(
            num_elements,
            dtype=torch.float32,
            device=f"cuda:{device_index}"
        )

        print(
            f"成功在 GPU {device_index} 上分配 "
            f"{target_bytes / GB:.2f} GB 显存"
        )

        return tensor

    except RuntimeError as e:
        print(f"GPU {device_index} 显存分配失败：{e}", file=sys.stderr)
        return None


def choose_gpu(candidates, args):
    """
    从符合条件的候选 GPU 里选择一张。

    candidates 元素格式：
    {
        "gpu_id": int,
        "info": nvmlMemoryInfo
    }
    """
    if len(candidates) == 0:
        return None

    if args.prefer == "order":
        return candidates[0]

    elif args.prefer == "lowest_used":
        return min(candidates, key=lambda x: x["info"].used)

    elif args.prefer == "most_free":
        return max(candidates, key=lambda x: x["info"].free)

    else:
        return candidates[0]


def print_start_info(args, gpu_ids):
    print("=" * 80)
    print("GPU 显存占用器启动")
    print(f"检测 GPU 范围：{gpu_ids}")
    print(f"运行模式：{args.mode}")
    print(f"检查间隔：{args.interval} 秒")
    print(f"选择策略：{args.prefer}")

    if args.mode == "ratio":
        print(f"判断条件：显存使用率低于 {args.threshold_ratio * 100:.1f}%")
        print(f"占用方式：占用总显存的 {args.target_ratio * 100:.1f}%")

    elif args.mode == "memory":
        print(f"判断条件：已用显存低于 {args.threshold_gb:.2f} GB")
        print(f"占用方式：占用 {args.target_gb:.2f} GB 显存")

    print("说明：一旦发现符合条件的 GPU，就占用该 GPU 并进入等待")
    print("=" * 80)


def main():
    args = parse_args()
    validate_args(args)

    if hasattr(_nvml_handle, "nvmlInit"):
        _nvml_handle.nvmlInit()

    device_count = get_device_count()
    gpu_ids = parse_gpu_ids(args.gpu_ids, device_count)

    print(f"检测到 {device_count} 张 GPU")
    print_start_info(args, gpu_ids)

    occupied_tensor = None
    occupied_gpu = None

    try:
        while True:
            print("-" * 80)
            print("开始检查候选 GPU...")

            qualified_candidates = []

            for gpu_id in gpu_ids:
                info = print_gpu_status(gpu_id)

                if is_gpu_qualified(info, args):
                    print(f"GPU {gpu_id} 符合占用条件")
                    qualified_candidates.append({
                        "gpu_id": gpu_id,
                        "info": info
                    })
                else:
                    print(f"GPU {gpu_id} 不符合占用条件")

            selected = choose_gpu(qualified_candidates, args)

            if selected is None:
                print(f"当前没有 GPU 符合条件，{args.interval} 秒后继续检查")
                time.sleep(args.interval)
                continue

            selected_gpu = selected["gpu_id"]
            selected_info = selected["info"]
            target_bytes = get_target_bytes(selected_info, args)

            print("-" * 80)
            print(f"最终选择 GPU {selected_gpu} 进行占用")

            if target_bytes > selected_info.free:
                print(
                    f"警告：你想占用 {target_bytes / GB:.2f} GB，"
                    f"但 GPU {selected_gpu} 当前空闲显存只有 {selected_info.free / GB:.2f} GB，"
                    f"可能会分配失败。",
                    file=sys.stderr
                )

            occupied_tensor = allocate_memory_by_bytes(
                selected_gpu,
                target_bytes
            )

            if occupied_tensor is not None:
                occupied_gpu = selected_gpu

                print("=" * 80)
                print(f"已占用 GPU {occupied_gpu}")
                print("程序将一直保持运行，不再继续检测其他 GPU")
                print("按 Ctrl+C 退出并释放显存")
                print("=" * 80)

                while True:
                    time.sleep(1)

            else:
                print(
                    f"GPU {selected_gpu} 占用失败，"
                    f"{args.interval} 秒后重新检查候选 GPU"
                )
                time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\n用户中断，准备释放显存并退出")

    finally:
        if occupied_tensor is not None:
            del occupied_tensor
            torch.cuda.empty_cache()
            print(f"GPU {occupied_gpu} 显存已释放")

        if hasattr(_nvml_handle, "nvmlShutdown"):
            _nvml_handle.nvmlShutdown()

        print("程序已退出")


if __name__ == "__main__":
    main()






# #!/usr/bin/env python3
# """
# 单卡 GPU 显存占用器

# 支持两种模式：

# 1. ratio 模式：
#    按显存使用率判断，低于阈值后，按总显存比例占用。
#    例如：低于 60% 时，占用总显存的 50%。

# 2. memory 模式：
#    按实际已用显存 GB 判断，低于指定 GB 后，占用固定 GB 显存。
#    例如：已用显存低于 20GB 时，占用 30GB。

# 依赖：
# pip install nvidia-ml-py torch
# """

# import time
# import argparse
# import sys

# try:
#     import nvidia_smi
#     nvidia_smi.nvmlInit()
#     _nvml_handle = nvidia_smi
# except ImportError:
#     try:
#         import pynvml
#         pynvml.nvmlInit()
#         _nvml_handle = pynvml
#         print(
#             "警告：建议安装 nvidia-ml-py：pip install nvidia-ml-py",
#             file=sys.stderr
#         )
#     except ImportError:
#         raise ImportError("需要安装 nvidia-ml-py 或 pynvml")

# import torch


# GB = 1024 ** 3


# def parse_args():
#     parser = argparse.ArgumentParser(description="单卡 GPU 显存占用器")

#     parser.add_argument(
#         "--gpu_id",
#         type=int,
#         default=3,
#         help="要监测和占用的 GPU 编号，默认 3"
#     )

#     parser.add_argument(
#         "--mode",
#         type=str,
#         choices=["ratio", "memory"],
#         default="ratio",
#         help="运行模式：ratio=按比例判断和占用，memory=按实际显存 GB 判断和占用"
#     )

#     parser.add_argument(
#         "--threshold_ratio",
#         type=float,
#         default=0.6,
#         help="ratio 模式下的显存使用率阈值，默认 0.6，即 60%%"
#     )

#     parser.add_argument(
#         "--target_ratio",
#         type=float,
#         default=0.5,
#         help="ratio 模式下的目标占用比例，默认 0.5，即占用总显存 50%%"
#     )

#     parser.add_argument(
#         "--threshold_gb",
#         type=float,
#         default=20.0,
#         help="memory 模式下的已用显存阈值，单位 GB，默认 20GB"
#     )

#     parser.add_argument(
#         "--target_gb",
#         type=float,
#         default=30.0,
#         help="memory 模式下要占用的显存大小，单位 GB，默认 30GB"
#     )

#     parser.add_argument(
#         "--interval",
#         type=int,
#         default=10,
#         help="检查间隔，单位秒，默认 10 秒"
#     )

#     return parser.parse_args()


# def get_device_count():
#     return _nvml_handle.nvmlDeviceGetCount()


# def get_memory_info(device_index):
#     handle = _nvml_handle.nvmlDeviceGetHandleByIndex(device_index)
#     return _nvml_handle.nvmlDeviceGetMemoryInfo(handle)


# def print_gpu_status(device_index):
#     info = get_memory_info(device_index)

#     used_gb = info.used / GB
#     total_gb = info.total / GB
#     free_gb = info.free / GB
#     usage_ratio = info.used / info.total

#     print(
#         f"GPU {device_index} 当前显存："
#         f"已用 {used_gb:.2f} GB / 总计 {total_gb:.2f} GB，"
#         f"空闲 {free_gb:.2f} GB，"
#         f"使用率 {usage_ratio * 100:.1f}%"
#     )

#     return info


# def allocate_memory_by_bytes(device_index, target_bytes):
#     """
#     在指定 GPU 上分配 target_bytes 字节显存。
#     """
#     num_elements = target_bytes // 4

#     try:
#         print(
#             f"准备在 GPU {device_index} 上分配 "
#             f"{target_bytes / GB:.2f} GB 显存..."
#         )

#         tensor = torch.zeros(
#             num_elements,
#             dtype=torch.float32,
#             device=f"cuda:{device_index}"
#         )

#         print(
#             f"成功在 GPU {device_index} 上分配 "
#             f"{target_bytes / GB:.2f} GB 显存"
#         )

#         return tensor

#     except RuntimeError as e:
#         print(f"GPU {device_index} 显存分配失败：{e}", file=sys.stderr)
#         return None


# def should_occupy_ratio_mode(info, threshold_ratio):
#     usage_ratio = info.used / info.total
#     return usage_ratio < threshold_ratio


# def should_occupy_memory_mode(info, threshold_gb):
#     used_gb = info.used / GB
#     return used_gb < threshold_gb


# def get_target_bytes_ratio_mode(info, target_ratio):
#     return int(info.total * target_ratio)


# def get_target_bytes_memory_mode(target_gb):
#     return int(target_gb * GB)


# def validate_args(args):
#     if args.gpu_id < 0:
#         print("错误：--gpu_id 不能小于 0", file=sys.stderr)
#         sys.exit(1)

#     if not 0 < args.threshold_ratio <= 1:
#         print("错误：--threshold_ratio 必须在 0 到 1 之间", file=sys.stderr)
#         sys.exit(1)

#     if not 0 < args.target_ratio <= 1:
#         print("错误：--target_ratio 必须在 0 到 1 之间", file=sys.stderr)
#         sys.exit(1)

#     if args.threshold_gb < 0:
#         print("错误：--threshold_gb 不能小于 0", file=sys.stderr)
#         sys.exit(1)

#     if args.target_gb <= 0:
#         print("错误：--target_gb 必须大于 0", file=sys.stderr)
#         sys.exit(1)

#     if args.interval <= 0:
#         print("错误：--interval 必须大于 0", file=sys.stderr)
#         sys.exit(1)


# def main():
#     args = parse_args()
#     validate_args(args)

#     if hasattr(_nvml_handle, "nvmlInit"):
#         _nvml_handle.nvmlInit()

#     device_count = get_device_count()
#     target_gpu = args.gpu_id

#     print(f"检测到 {device_count} 张 GPU")

#     if target_gpu >= device_count:
#         print(
#             f"错误：GPU {target_gpu} 不存在，当前机器只有 {device_count} 张 GPU",
#             file=sys.stderr
#         )
#         sys.exit(1)

#     print("=" * 70)
#     print(f"只监测 GPU：{target_gpu}")
#     print(f"运行模式：{args.mode}")
#     print(f"检查间隔：{args.interval} 秒")

#     if args.mode == "ratio":
#         print(f"判断条件：显存使用率低于 {args.threshold_ratio * 100:.1f}%")
#         print(f"占用方式：占用总显存的 {args.target_ratio * 100:.1f}%")

#     elif args.mode == "memory":
#         print(f"判断条件：已用显存低于 {args.threshold_gb:.2f} GB")
#         print(f"占用方式：占用 {args.target_gb:.2f} GB 显存")

#     print("=" * 70)

#     occupied_tensor = None

#     try:
#         while True:
#             info = print_gpu_status(target_gpu)

#             if args.mode == "ratio":
#                 should_occupy = should_occupy_ratio_mode(
#                     info,
#                     args.threshold_ratio
#                 )
#                 target_bytes = get_target_bytes_ratio_mode(
#                     info,
#                     args.target_ratio
#                 )

#                 if should_occupy:
#                     print(
#                         f"GPU {target_gpu} 显存使用率低于 "
#                         f"{args.threshold_ratio * 100:.1f}%，开始占用"
#                     )
#                 else:
#                     print(
#                         f"GPU {target_gpu} 显存使用率不低于阈值，"
#                         f"{args.interval} 秒后继续检查"
#                     )

#             elif args.mode == "memory":
#                 should_occupy = should_occupy_memory_mode(
#                     info,
#                     args.threshold_gb
#                 )
#                 target_bytes = get_target_bytes_memory_mode(
#                     args.target_gb
#                 )

#                 if should_occupy:
#                     print(
#                         f"GPU {target_gpu} 已用显存低于 "
#                         f"{args.threshold_gb:.2f} GB，开始占用"
#                     )
#                 else:
#                     print(
#                         f"GPU {target_gpu} 已用显存不低于阈值，"
#                         f"{args.interval} 秒后继续检查"
#                     )

#             else:
#                 print(f"未知模式：{args.mode}", file=sys.stderr)
#                 sys.exit(1)

#             if should_occupy:
#                 if target_bytes > info.free:
#                     print(
#                         f"警告：你想占用 {target_bytes / GB:.2f} GB，"
#                         f"但当前空闲显存只有 {info.free / GB:.2f} GB，"
#                         f"可能会分配失败。",
#                         file=sys.stderr
#                     )

#                 occupied_tensor = allocate_memory_by_bytes(
#                     target_gpu,
#                     target_bytes
#                 )

#                 if occupied_tensor is not None:
#                     print("=" * 70)
#                     print(f"已占用 GPU {target_gpu}")
#                     print("程序将一直保持运行，不再继续监测")
#                     print("按 Ctrl+C 退出并释放显存")
#                     print("=" * 70)

#                     while True:
#                         time.sleep(1)

#                 else:
#                     print(f"占用失败，{args.interval} 秒后继续检查")

#             time.sleep(args.interval)

#     except KeyboardInterrupt:
#         print("\n用户中断，准备释放显存并退出")

#     finally:
#         if occupied_tensor is not None:
#             del occupied_tensor
#             torch.cuda.empty_cache()
#             print("显存已释放")

#         if hasattr(_nvml_handle, "nvmlShutdown"):
#             _nvml_handle.nvmlShutdown()

#         print("程序已退出")


# if __name__ == "__main__":
#     main()



