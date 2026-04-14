# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import os
import openpyxl
import psutil
import gc
import time
import traceback
import sys
from datetime import datetime

import nibabel as nib
import numpy as np
import torch
import SimpleITK as sitk
from utils.data_utils import get_loader  # 使用原始的data_utils
from utils.utils import dice, resample_3d

from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR


class MemoryMonitor:
    def __init__(self, log_file="memory_log_pelvic.txt"):
        self.log_file = log_file
        self.process = psutil.Process(os.getpid())
        self.start_time = time.time()

        # 写入日志头
        with open(self.log_file, 'w') as f:
            f.write("Timestamp,Batch,Step,RSS_MB,VMS_MB,Process_%,System_Available_MB,System_%\n")

    def log_memory(self, batch_num, step_name):
        """记录内存使用情况"""
        try:
            memory_info = self.process.memory_info()
            system_memory = psutil.virtual_memory()

            timestamp = datetime.now().strftime("%H:%M:%S")
            rss_mb = memory_info.rss / 1024 / 1024
            vms_mb = memory_info.vms / 1024 / 1024
            process_percent = self.process.memory_percent()
            system_available = system_memory.available / 1024 / 1024
            system_percent = system_memory.percent

            # 写入日志文件
            with open(self.log_file, 'a') as f:
                f.write(
                    f"{timestamp},{batch_num},{step_name},{rss_mb:.1f},{vms_mb:.1f},{process_percent:.1f},{system_available:.1f},{system_percent:.1f}\n")

            # 打印到控制台
            print(
                f"[{timestamp}] Batch {batch_num} - {step_name}: RSS={rss_mb:.1f}MB, VMS={vms_mb:.1f}MB, Process%={process_percent:.1f}%, System%={system_percent:.1f}%")

            # 检查内存警告
            if system_percent > 90:
                print(f"⚠️  WARNING: System memory usage is {system_percent:.1f}%!")
                return False
            if process_percent > 50:
                print(f"⚠️  WARNING: Process memory usage is {process_percent:.1f}%!")
                return False
            return True
        except Exception as e:
            print(f"Error in memory monitoring: {e}")
            return True


parser = argparse.ArgumentParser(description="Swin UNETR segmentation pipeline")
parser.add_argument(
    "--pretrained_dir", default="./result/pelvic_swin_dice1CE1_zhr/", type=str, help="pretrained checkpoint directory"
)
# # 新增：单个文件处理参数
# parser.add_argument("--input_file", type=str, help="input image file path (single file)")
# parser.add_argument("--output_dir", type=str, help="output directory for results")
# # 新增：自定义批量处理参数
# parser.add_argument("--input_folder", type=str, help="input folder path containing multiple image files")
# parser.add_argument("--output_folder", type=str, help="output folder path for batch results")
# 统一输入输出参数
parser.add_argument("-i", "--input", type=str, help="input path: single file path or folder path")
parser.add_argument("-o", "--output", type=str, help="output path: directory path for results")
# 保留原有参数用于批量处理
parser.add_argument("--data_dir", default="./dataset/", type=str, help="dataset directory")
parser.add_argument("--exp_name", default="pelvic_swin_dice1CE1_zhr/", type=str, help="experiment name")
parser.add_argument("--json_list", default="dataset_pelvic.json", type=str, help="dataset json file")
parser.add_argument(
    "--pretrained_model_name",
    default="model.pt",
    type=str,
    help="pretrained model name",
)
parser.add_argument("--feature_size", default=48, type=int, help="feature size")
parser.add_argument("--infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
parser.add_argument("--in_channels", default=1, type=int, help="number of input channels")
parser.add_argument("--out_channels", default=25, type=int, help="number of output channels")
parser.add_argument("--a_min", default=-1000.0, type=float, help="a_min in ScaleIntensityRanged")
parser.add_argument("--a_max", default=1500.0, type=float, help="a_max in ScaleIntensityRanged")
parser.add_argument("--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged")
parser.add_argument("--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged")
parser.add_argument("--space_x", default=1.5, type=float, help="spacing in x direction")
parser.add_argument("--space_y", default=1.5, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=3.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=96, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=96, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=96, type=int, help="roi size in z direction")
parser.add_argument("--dropout_rate", default=0.0, type=float, help="dropout rate")
parser.add_argument("--distributed", action="store_true", help="start distributed training")
parser.add_argument("--workers", default=0, type=int, help="number of workers")  # 设为0避免多进程问题
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--spatial_dims", default=3, type=int, help="spatial dimension of input data")
parser.add_argument("--use_checkpoint", action="store_true", help="use gradient checkpointing to save memory")
# 新增CPU优化参数
parser.add_argument("--sw_batch_size", default=1, type=int, help="sliding window batch size for CPU inference")
# 新增安全参数
parser.add_argument("--max_samples", default=-1, type=int,
                    help="maximum number of samples to process (-1 for all samples)")
parser.add_argument("--memory_limit_gb", default=8, type=float, help="memory limit in GB")
# 后处理参数
parser.add_argument("--enable_postprocess", action="store_true", help="enable post-processing")
parser.add_argument("--postprocess_mode", default="all", type=str, help="postprocess mode: all, cca_only, lr_only")


def read_json_file(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
        return data


def check_system_resources():
    """检查系统资源"""
    try:
        # 检查内存
        memory = psutil.virtual_memory()
        print(f"System Memory: {memory.total / 1024 ** 3:.1f}GB total, {memory.available / 1024 ** 3:.1f}GB available")

        # 检查CPU
        cpu_count = psutil.cpu_count()
        print(f"CPU Cores: {cpu_count}")

        # 检查磁盘空间
        disk = psutil.disk_usage('.')
        print(f"Disk Space: {disk.free / 1024 ** 3:.1f}GB available")

        return True
    except Exception as e:
        print(f"Error checking system resources: {e}")
        return False


def get_left_right_orientation(image_sitk):
    """
    根据图像的方向矩阵推断左右方向。
    """
    direction = image_sitk.GetDirection()
    is_left_right_flipped = direction[0] > 0
    return is_left_right_flipped


def process_left_right_organ_pair(prediction_np, organ_mask, left_label, right_label, is_left_right_flipped,
                                  threshold_x, width):
    """
    对左右器官进行后处理，修正标签并返回处理后的结果。
    """
    # 对器官掩膜进行连通组件分析
    organ_binary = sitk.GetImageFromArray(organ_mask.astype(np.uint8))
    connected_components = sitk.ConnectedComponent(organ_binary)

    # 按照组件大小重新标记
    relabeled_components = sitk.RelabelComponent(connected_components, sortByObjectSize=True)
    relabeled_components_np = sitk.GetArrayFromImage(relabeled_components)

    postprocessed_np = np.copy(prediction_np)

    # 遍历每个连通组件（从1开始，因为0是背景）
    for component_idx in range(1, int(np.max(relabeled_components_np)) + 1):
        component_mask = (relabeled_components_np == component_idx)

        # 计算该组件在x轴方向上的质心位置
        coords = np.argwhere(component_mask)
        mean_x = np.mean(coords[:, 2])  # x轴对应第3个维度（宽度）

        # 根据图像的方向矩阵判断左右
        if is_left_right_flipped:
            # 左右翻转时，交换左右标签
            if mean_x < threshold_x * width:
                postprocessed_np[component_mask] = right_label
            else:
                postprocessed_np[component_mask] = left_label
        else:
            # 正常情况
            if mean_x < threshold_x * width:
                postprocessed_np[component_mask] = left_label
            else:
                postprocessed_np[component_mask] = right_label

    return postprocessed_np


def postprocess_left_right_organs(prediction_np, organ_pairs, threshold_x=0.5):
    """
    对左右器官进行后处理
    """
    postprocessed_prediction_np = np.copy(prediction_np)

    # 获取图像的维度
    depth, height, width = prediction_np.shape

    # 创建SimpleITK图像用于方向判断
    prediction_sitk = sitk.GetImageFromArray(prediction_np)
    is_left_right_flipped = get_left_right_orientation(prediction_sitk)

    # 遍历每一对左右器官标签
    for left_label, right_label in organ_pairs:
        # 创建左右器官的掩膜
        organ_mask = (prediction_np == left_label) | (prediction_np == right_label)

        # 对该对左右器官进行处理
        postprocessed_prediction_np = process_left_right_organ_pair(
            postprocessed_prediction_np, organ_mask, left_label, right_label,
            is_left_right_flipped, threshold_x, width
        )

    return postprocessed_prediction_np


def max_connected_domain(itk_mask):
    """
    获取mask中最大连通域
    """
    cc_filter = sitk.ConnectedComponentImageFilter()
    cc_filter.SetFullyConnected(True)
    output_mask = cc_filter.Execute(itk_mask)

    lss_filter = sitk.LabelShapeStatisticsImageFilter()
    lss_filter.Execute(output_mask)

    num_connected_label = cc_filter.GetObjectCount()  # 获取连通域个数

    area_max_label = 0  # 最大的连通域的label
    area_max = 0

    # 连通域label从1开始，0表示背景
    for i in range(1, num_connected_label + 1):
        area = lss_filter.GetNumberOfPixels(i)  # 根据label获取连通域面积
        if area > area_max:
            area_max_label = i
            area_max = area

    np_output_mask = sitk.GetArrayFromImage(output_mask)

    res_mask = np.zeros_like(np_output_mask)
    res_mask[np_output_mask == area_max_label] = 1

    return res_mask


def postprocess_connected_components(prediction_np):
    """
    对每个器官进行连通组件分析，保留最大连通域
    """
    processed_prediction_np = np.zeros_like(prediction_np, dtype=prediction_np.dtype)
    unique_labels = np.unique(prediction_np)

    for label in unique_labels:
        if label == 0:  # 跳过背景标签
            continue

        # 提取当前器官的二值掩码
        organ_mask = np.zeros_like(prediction_np, dtype=prediction_np.dtype)
        organ_mask[prediction_np == label] = 1
        organ_img = sitk.GetImageFromArray(organ_mask)

        # 处理图像，保留每个器官的最大连通域
        res_mask = max_connected_domain(organ_img)
        processed_prediction_np[res_mask != 0] = label

    return processed_prediction_np


def merge_organ_labels(cca_result, lr_result, original_result, organ_config):
    """
    合并不同后处理结果的器官标签
    """
    merged_result = np.zeros_like(original_result, dtype=np.int32)

    # 从CCA结果中提取指定标签
    for label in organ_config['cca_labels']:
        merged_result[cca_result == label] = label

    # 从LR结果中提取指定标签
    for label in organ_config['lr_labels']:
        merged_result[lr_result == label] = label

    # 从原始结果中提取指定标签
    for label in organ_config['original_labels']:
        merged_result[original_result == label] = label

    return merged_result


def process_single_file(input_file, output_dir, model, device, args, monitor):
    """
    处理单个文件的推理和后处理
    """
    print(f"Processing single file: {input_file}")

    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 读取输入文件
    try:
        input_img = nib.load(input_file)
        input_data = input_img.get_fdata()
        original_affine = input_img.affine
        original_header = input_img.header

        print(f"Input shape: {input_data.shape}")
        print(f"Input affine: {original_affine}")

        # 数据预处理：转换为PyTorch张量格式
        # 假设输入是3D图像，需要添加batch和channel维度
        if len(input_data.shape) == 3:
            input_tensor = torch.from_numpy(input_data).float()
            input_tensor = input_tensor.unsqueeze(0).unsqueeze(0)  # 添加batch和channel维度
        else:
            raise ValueError(f"Expected 3D image, got shape {input_data.shape}")

        # 移动到设备
        input_tensor = input_tensor.to(device)

        # 记录内存状态
        monitor.log_memory(1, "Single_File_Data_Loaded")

        # 推理
        print("Starting inference...")
        start_time = time.time()

        with torch.no_grad():
            outputs = sliding_window_inference(
                input_tensor,
                (args.roi_x, args.roi_y, args.roi_z),
                args.sw_batch_size,
                model,
                overlap=args.infer_overlap,
                mode="constant"
            )

        inference_time = time.time() - start_time
        print(f"Inference completed in {inference_time:.2f} seconds")

        # 后处理
        outputs = torch.softmax(outputs, 1).cpu().numpy()
        outputs = np.argmax(outputs, axis=1).astype(np.uint8)[0]

        # 如果输出尺寸与输入不同，进行重采样
        if outputs.shape != input_data.shape:
            print(f"Resampling output from {outputs.shape} to {input_data.shape}")
            outputs = resample_3d(outputs, input_data.shape)

        monitor.log_memory(1, "Single_File_Inference_Complete")

        # 保存原始预测结果
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        if base_name.endswith('.nii'):
            base_name = base_name[:-4]

        raw_output_path = os.path.join(output_dir, f"{base_name}_raw.nii.gz")
        nib.save(nib.Nifti1Image(outputs.astype(np.uint8), original_affine), raw_output_path)
        print(f"Saved raw prediction to: {raw_output_path}")

        # 如果启用后处理
        if args.enable_postprocess:
            print("Starting post-processing...")
            monitor.log_memory(1, "Single_File_PostProcess_Start")

            try:
                # 定义器官配置
                organ_pairs = [
                    (7, 8),  # 左肾上腺和右肾上腺
                    (11, 12),
                    (13, 14),
                    (15, 16),
                    (19, 20),
                ]

                organ_config = {
                    'cca_labels': [4, 5, 9, 10],
                    'lr_labels': [7, 8, 11, 12, 13, 14, 15, 16, 19, 20],
                    'original_labels': [1, 2, 3, 6, 17, 18, 21, 22, 23, 24]
                }

                # 根据后处理模式选择处理方式
                if args.postprocess_mode in ["all", "cca_only"]:
                    cca_result = postprocess_connected_components(outputs)
                    print("CCA post-processing completed")

                if args.postprocess_mode in ["all", "lr_only"]:
                    lr_result = postprocess_left_right_organs(outputs, organ_pairs)
                    print("LR post-processing completed")

                # 合并结果
                if args.postprocess_mode == "all":
                    final_result = merge_organ_labels(cca_result, lr_result, outputs, organ_config)
                elif args.postprocess_mode == "cca_only":
                    final_result = cca_result
                elif args.postprocess_mode == "lr_only":
                    final_result = lr_result
                else:
                    final_result = outputs

                # 保存最终结果
                final_output_path = os.path.join(output_dir, f"{base_name}_final.nii.gz")
                nib.save(nib.Nifti1Image(final_result.astype(np.uint8), original_affine), final_output_path)
                print(f"Saved final post-processed result to: {final_output_path}")
                monitor.log_memory(1, "Single_File_PostProcess_Complete")

            except Exception as e:
                print(f"Error in post-processing: {e}")
                traceback.print_exc()
                # 如果后处理失败，保存原始结果
                final_output_path = os.path.join(output_dir, f"{base_name}_final.nii.gz")
                nib.save(nib.Nifti1Image(outputs.astype(np.uint8), original_affine), final_output_path)
                print(f"Post-processing failed, saved original result to: {final_output_path}")

        print(f"Successfully processed: {input_file}")
        return True

    except Exception as e:
        print(f"Error processing file {input_file}: {e}")
        traceback.print_exc()
        return False


def get_image_files_from_folder(folder_path):
    """
    从文件夹中获取所有支持的图像文件
    """
    supported_extensions = ['.nii.gz', '.nii', '.nifti']
    image_files = []

    if not os.path.exists(folder_path):
        print(f"Error: Input folder {folder_path} does not exist")
        return []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            # 检查文件扩展名
            for ext in supported_extensions:
                if filename.lower().endswith(ext):
                    image_files.append(file_path)
                    break

    return sorted(image_files)


def process_custom_batch(input_folder, output_folder, model, device, args, monitor):
    """
    处理自定义批量文件
    """
    print(f"Processing custom batch from folder: {input_folder}")
    print(f"Output folder: {output_folder}")

    # 创建输出目录
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 获取所有图像文件
    image_files = get_image_files_from_folder(input_folder)

    if not image_files:
        print(f"No supported image files found in {input_folder}")
        return False

    print(f"Found {len(image_files)} image files to process")

    # 限制处理的样本数量
    if args.max_samples != -1:
        image_files = image_files[:args.max_samples]
        print(f"Limited to {len(image_files)} files due to max_samples={args.max_samples}")

    # 处理每个文件
    successful_count = 0
    total_count = len(image_files)

    for i, input_file in enumerate(image_files):
        file_num = i + 1
        print(f"\n{'=' * 60}")
        print(f"Processing file {file_num}/{total_count}: {os.path.basename(input_file)}")

        # 记录内存状态
        monitor.log_memory(file_num, f"Batch_File_{file_num}_Start")

        try:
            # 处理单个文件
            success = process_single_file(input_file, output_folder, model, device, args, monitor)

            if success:
                successful_count += 1
                print(f"✅ Successfully processed file {file_num}/{total_count}")
            else:
                print(f"❌ Failed to process file {file_num}/{total_count}")

            # 记录内存状态
            monitor.log_memory(file_num, f"Batch_File_{file_num}_Complete")

            # 清理内存
            gc.collect()
            monitor.log_memory(file_num, f"Batch_File_{file_num}_Memory_Cleaned")

        except Exception as e:
            print(f"❌ Error processing file {file_num}/{total_count}: {e}")
            traceback.print_exc()
            monitor.log_memory(file_num, f"Batch_File_{file_num}_ERROR")
            continue

    print(f"\n{'=' * 60}")
    print(f"Custom batch processing completed!")
    print(f"Successfully processed: {successful_count}/{total_count} files")

    if successful_count == total_count:
        print("�� All files processed successfully!")
    elif successful_count > 0:
        print(f"⚠️  {total_count - successful_count} files failed to process")
    else:
        print("❌ No files were processed successfully")

    return successful_count > 0


# 添加模式检测函数
def detect_processing_mode(args):
    """
    检测并验证处理模式
    返回: "single_file", "custom_batch", "json_batch" 或错误信息
    """
    # 检查是否指定了输入输出参数
    has_io_params = bool(args.input and args.output)

    if not has_io_params:
        # 如果没有指定输入输出参数，使用JSON批量模式
        return "json_batch"

    # 检查输入路径是否存在
    if not os.path.exists(args.input):
        return f"Error: Input path '{args.input}' does not exist"

    # 检查输入路径类型
    if os.path.isfile(args.input):
        # 单个文件模式
        return "single_file"
    elif os.path.isdir(args.input):
        # 文件夹模式（自定义批量）
        return "custom_batch"
    else:
        return f"Error: Input path '{args.input}' is neither a file nor a directory"


def main():
    args = parser.parse_args()
    args.test_mode = True

    # 检查系统资源
    print("Checking system resources...")
    if not check_system_resources():
        print("Failed to check system resources, but continuing...")

    # 初始化内存监测器
    monitor = MemoryMonitor()

    # 强制使用CPU设备
    device = torch.device('cuda:1')
    print(f"Using device: {device}")

    # 设置PyTorch线程数以减少内存使用
    torch.set_num_threads(4)  # 限制线程数
    print(f"PyTorch threads: {torch.get_num_threads()}")

    # 记录初始内存状态
    monitor.log_memory(0, "Initialization")

    # 检查处理模式
    mode = detect_processing_mode(args)
    if mode == "single_file":
        print("Single file processing mode")
        return process_single_file_mode(args, device, monitor)
    elif mode == "custom_batch":
        print("Custom batch processing mode")
        return process_custom_batch_mode(args, device, monitor)
    elif mode == "json_batch":
        print("JSON batch processing mode")
        return process_batch_mode(args, device, monitor)
    else:
        print(f"Error: {mode}")
        return False


# 修改处理函数
def process_single_file_mode(args, device, monitor):
    """
    单个文件处理模式
    """
    # 检查输入文件是否存在
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} does not exist")
        return False

    # 加载模型
    model = load_model(args, device, monitor)
    if model is None:
        return False

    # 处理单个文件
    success = process_single_file(args.input, args.output, model, device, args, monitor)

    if success:
        print("Single file processing completed successfully!")
    else:
        print("Single file processing failed!")

    return success


def process_custom_batch_mode(args, device, monitor):
    """
    自定义批量处理模式
    """
    # 检查输入文件夹是否存在
    if not os.path.exists(args.input):
        print(f"Error: Input folder {args.input} does not exist")
        return False

    # 加载模型
    model = load_model(args, device, monitor)
    if model is None:
        return False

    # 处理自定义批量文件
    success = process_custom_batch(args.input, args.output, model, device, args, monitor)

    if success:
        print("Custom batch processing completed successfully!")
    else:
        print("Custom batch processing failed!")

    return success


def load_model(args, device, monitor):
    """
    加载模型
    """
    pretrained_dir = args.pretrained_dir
    model_name = args.pretrained_model_name

    # 加载模型到CPU
    pretrained_pth = os.path.join(pretrained_dir, model_name)
    print(f"Loading model from: {pretrained_pth}")
    monitor.log_memory(0, "Before_Model_Load")

    try:
        model = SwinUNETR(
            img_size=96,
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            feature_size=args.feature_size,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            use_checkpoint=args.use_checkpoint,
        )

        # 使用map_location确保模型加载到CPU
        model_dict = torch.load(pretrained_pth, map_location=device)["state_dict"]
        model.load_state_dict(model_dict)
        model.eval()
        model.to(device)
        print("Model loaded successfully to CPU")
        monitor.log_memory(0, "After_Model_Load")

        # 清理GPU内存（如果有的话）
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        traceback.print_exc()
        return None


def process_batch_mode(args, device, monitor):
    """
    批量处理模式（原有功能）
    """

    # 将数据写入xlsx
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    en_organ = []
    ch_organ = []
    json_file = read_json_file(os.path.join(args.data_dir, args.json_list))
    organ_dict_en = json_file["labels"]
    organ_dict_ch = json_file["labels_ch"]
    for k in organ_dict_en:
        en_organ.append(organ_dict_en[k])
    for k in organ_dict_ch:
        ch_organ.append(organ_dict_ch[k])
    col_num = 1
    for row, value in enumerate(en_organ, start=1):
        sheet.cell(row=row, column=col_num, value=value)
    col_num = 2
    for row, value in enumerate(ch_organ, start=1):
        sheet.cell(row=row, column=col_num, value=value)

    output_directory = "./outputs/" + args.exp_name
    predict_path = os.path.join(output_directory, "predict_cpu_safe")
    if not os.path.exists(predict_path):
        os.makedirs(predict_path)

    # 如果启用后处理，创建后处理输出目录
    if args.enable_postprocess:
        postprocess_path = os.path.join(output_directory, "predict_final")
        if not os.path.exists(postprocess_path):
            os.makedirs(postprocess_path)

    val_loader = get_loader(args)

    # 加载模型
    model = load_model(args, device, monitor)
    if model is None:
        return False

    with torch.no_grad():
        count = [0 for i in range(0, args.out_channels - 1)]
        dice_all = [0 for i in range(0, args.out_channels - 1)]
        dice_avg = [0 for i in range(0, args.out_channels - 1)]
        col_num = 3

        # 限制处理的样本数量
        if args.max_samples == -1:
            max_samples = len(val_loader)
        else:
            max_samples = min(args.max_samples, len(val_loader))
        print(f"Processing {max_samples} samples out of {len(val_loader)} total samples")

        for i, batch in enumerate(val_loader):
            if args.max_samples != -1 and i >= max_samples:
                print(f"Reached maximum samples limit ({max_samples}), stopping...")
                break

            batch_num = i + 1
            print(f"\n{'=' * 60}")
            print(f"Processing batch {batch_num}/{max_samples}")
            monitor.log_memory(batch_num, "Start")

            try:
                # 将数据移动到CPU
                val_inputs, val_labels = (batch["image"].to(device), batch["label"].to(device))
                monitor.log_memory(batch_num, "Data_Loaded")

                original_affine = batch["label_meta_dict"]["affine"][0].numpy()
                _, _, h, w, d = val_labels.shape
                target_shape = (h, w, d)
                img_name = batch["image_meta_dict"]["filename_or_obj"][0].split("/")[-1]
                data = [img_name[:-7]]

                print(f"Inference on case {img_name}")
                print(f"Input shape: {val_inputs.shape}")
                print(f"Target shape: {target_shape}")

                # 检查内存状态
                if not monitor.log_memory(batch_num, "Before_Inference"):
                    print("⚠️  Memory usage too high, skipping this batch...")
                    continue

                # 使用较小的sw_batch_size以适应CPU内存
                start_time = time.time()
                val_outputs = sliding_window_inference(
                    val_inputs,
                    (args.roi_x, args.roi_y, args.roi_z),
                    args.sw_batch_size,
                    model,
                    overlap=args.infer_overlap,
                    mode="constant"  # 使用constant模式减少计算量
                )
                inference_time = time.time() - start_time

                monitor.log_memory(batch_num, "Inference_Complete")
                print(f"Inference completed in {inference_time:.2f} seconds")

                # 后处理
                val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
                val_outputs = np.argmax(val_outputs, axis=1).astype(np.uint8)[0]
                val_labels = val_labels.cpu().numpy()[0, 0, :, :, :]
                print(f"Target shape: {target_shape}")
                val_outputs = resample_3d(val_outputs, target_shape)
                print(f"Output shape: {val_outputs.shape}")

                monitor.log_memory(batch_num, "Post_Processing_Complete")

                # 保存原始预测结果
                output_path = os.path.join(predict_path, img_name)
                nib.save(
                    nib.Nifti1Image(val_outputs.astype(np.uint8), original_affine),
                    output_path
                )
                print(f"Saved prediction to: {output_path}")
                monitor.log_memory(batch_num, "Saved")

                # 如果启用后处理，进行后处理
                if args.enable_postprocess:
                    print("Starting post-processing...")
                    monitor.log_memory(batch_num, "PostProcess_Start")

                    try:
                        # 定义器官配置（根据你的数据集调整）
                        organ_pairs = [
                            (7, 8),  # 左肾上腺和右肾上腺
                            (11, 12),
                            (13, 14),
                            (15, 16),
                            (19, 20),
                            # 其他左右器官对
                            # 可以继续添加更多器官对
                        ]

                        organ_config = {
                            'cca_labels': [4, 5, 9, 10],  # 从CCA结果中提取的标签
                            'lr_labels': [7, 8, 11, 12, 13, 14, 15, 16, 19, 20],  # 从LR结果中提取的标签
                            'original_labels': [1, 2, 3, 6, 17, 18, 21, 22, 23, 24]  # 从原始结果中提取的标签
                        }

                        # 根据后处理模式选择处理方式
                        if args.postprocess_mode in ["all", "cca_only"]:
                            # 连通组件分析
                            cca_result = postprocess_connected_components(val_outputs)
                            print("CCA post-processing completed")

                        if args.postprocess_mode in ["all", "lr_only"]:
                            # 左右器官处理
                            lr_result = postprocess_left_right_organs(val_outputs, organ_pairs)
                            print("LR post-processing completed")

                        # 合并结果
                        if args.postprocess_mode == "all":
                            final_result = merge_organ_labels(cca_result, lr_result, val_outputs, organ_config)
                        elif args.postprocess_mode == "cca_only":
                            final_result = cca_result
                        elif args.postprocess_mode == "lr_only":
                            final_result = lr_result
                        else:
                            final_result = val_outputs

                        # 保存最终结果
                        final_output_path = os.path.join(postprocess_path, img_name)
                        nib.save(
                            nib.Nifti1Image(final_result.astype(np.uint8), original_affine),
                            final_output_path
                        )
                        print(f"Saved final post-processed result to: {final_output_path}")
                        monitor.log_memory(batch_num, "PostProcess_Complete")

                    except Exception as e:
                        print(f"Error in post-processing: {e}")
                        traceback.print_exc()
                        # 如果后处理失败，保存原始结果到最终目录
                        final_output_path = os.path.join(postprocess_path, img_name)
                        nib.save(
                            nib.Nifti1Image(val_outputs.astype(np.uint8), original_affine),
                            final_output_path
                        )
                        print(f"Post-processing failed, saved original result to: {final_output_path}")

                # 清理内存
                del val_inputs, val_labels, val_outputs
                gc.collect()
                monitor.log_memory(batch_num, "Memory_Cleaned")

            except Exception as e:
                print(f"Error processing batch {batch_num}: {e}")
                print(f"Error details:")
                traceback.print_exc()
                monitor.log_memory(batch_num, "ERROR")
                continue

        print(f"\n{'=' * 60}")
        print("Processing completed successfully!")
        monitor.log_memory(0, "Final")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcess interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Unexpected error: {e}")
        traceback.print_exc()
        sys.exit(1)
