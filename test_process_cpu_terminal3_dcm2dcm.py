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
# ======================== 新增/修改的导入 ========================
from monai import transforms

# pydicom 是 MONAI 的 ITKReader 读取 DICOM 文件所必需的
try:
    import pydicom
except ImportError:
    print("pydicom is not installed. Please install it using: pip install pydicom")
    pydicom = None
# 可选：rt-utils 用于便捷创建 RTSTRUCT（推荐）
try:
    from rt_utils import RTStructBuilder
except ImportError:
    RTStructBuilder = None


# ==========================================================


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
parser.add_argument("-i", "--input", type=str,
                    help="input path: single file path (.nii.gz) or DICOM series folder path")
parser.add_argument("-o", "--output", type=str, help="output path: directory path for results")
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
parser.add_argument("--workers", default=0, type=int, help="number of workers")
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--spatial_dims", default=3, type=int, help="spatial dimension of input data")
parser.add_argument("--use_checkpoint", action="store_true", help="use gradient checkpointing to save memory")
parser.add_argument("--sw_batch_size", default=1, type=int, help="sliding window batch size for CPU inference")
parser.add_argument("--max_samples", default=-1, type=int,
                    help="maximum number of samples to process (-1 for all samples)")
parser.add_argument("--memory_limit_gb", default=8, type=float, help="memory limit in GB")
parser.add_argument("--enable_postprocess", action="store_true", help="enable post-processing")
parser.add_argument("--postprocess_mode", default="all", type=str, help="postprocess mode: all, cca_only, lr_only")


def read_json_file(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
        return data


def check_system_resources():
    """检查系统资源"""
    try:
        memory = psutil.virtual_memory()
        print(f"System Memory: {memory.total / 1024 ** 3:.1f}GB total, {memory.available / 1024 ** 3:.1f}GB available")
        cpu_count = psutil.cpu_count()
        print(f"CPU Cores: {cpu_count}")
        disk = psutil.disk_usage('.')
        print(f"Disk Space: {disk.free / 1024 ** 3:.1f}GB available")
        return True
    except Exception as e:
        print(f"Error checking system resources: {e}")
        return False


# ======================== MODIFIED FUNCTION V1: 使预处理流程更灵活 ========================
def create_inference_transform(args, reader=None):
    """
    根据args参数创建一个用于推理的MONAI预处理管道。
    V1: 允许传入一个自定义的 reader, 用于支持 DICOM 等格式。
    """
    print(f"Creating inference transform... (Reader: {reader or 'default'})")
    return transforms.Compose(
        [
            transforms.LoadImaged(keys=["image"], reader=reader),
            transforms.EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
            transforms.Orientationd(keys=["image"], axcodes="RAS"),
            transforms.Spacingd(
                keys=["image"],
                pixdim=(args.space_x, args.space_y, args.space_z),
                mode="bilinear"
            ),
            transforms.ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True
            ),
            transforms.CropForegroundd(keys=["image"], source_key="image"),
            transforms.ToTensord(keys=["image"]),
        ]
    )


# ======================================================================

# ======================== NEW: DICOM 专用推理 Transform ========================
def create_inference_transform_dicom(args):
    """
    DICOM 模式下的预处理：避免改变几何的操作（不做 Orientationd / CropForegroundd）。
    仅做通道、Spacing（可选）、强度归一化和张量化，最大限度保持与 DICOM 的坐标一致性。
    """
    return transforms.Compose(
        [
            transforms.LoadImaged(keys=["image"], reader="ITKReader"),
            transforms.EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
            transforms.Spacingd(
                keys=["image"],
                pixdim=(args.space_x, args.space_y, args.space_z),
                mode="bilinear"
            ),
            transforms.ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True
            ),
            transforms.ToTensord(keys=["image"]),
        ]
    )


# ======================================================================

def get_left_right_orientation(image_sitk):
    direction = image_sitk.GetDirection()
    is_left_right_flipped = direction[0] > 0
    return is_left_right_flipped


def process_left_right_organ_pair(prediction_np, organ_mask, left_label, right_label, is_left_right_flipped,
                                  threshold_x, width):
    organ_binary = sitk.GetImageFromArray(organ_mask.astype(np.uint8))
    connected_components = sitk.ConnectedComponent(organ_binary)
    relabeled_components = sitk.RelabelComponent(connected_components, sortByObjectSize=True)
    relabeled_components_np = sitk.GetArrayFromImage(relabeled_components)
    postprocessed_np = np.copy(prediction_np)
    for component_idx in range(1, int(np.max(relabeled_components_np)) + 1):
        component_mask = (relabeled_components_np == component_idx)
        coords = np.argwhere(component_mask)
        mean_x = np.mean(coords[:, 2])
        if is_left_right_flipped:
            if mean_x < threshold_x * width:
                postprocessed_np[component_mask] = right_label
            else:
                postprocessed_np[component_mask] = left_label
        else:
            if mean_x < threshold_x * width:
                postprocessed_np[component_mask] = left_label
            else:
                postprocessed_np[component_mask] = right_label
    return postprocessed_np


def postprocess_left_right_organs(prediction_sitk, organ_pairs, threshold_x=0.5):
    prediction_np = sitk.GetArrayFromImage(prediction_sitk)
    postprocessed_prediction_np = np.copy(prediction_np)
    is_left_right_flipped = get_left_right_orientation(prediction_sitk)
    print(f"Image left-right flipped status for post-processing: {is_left_right_flipped}")
    depth, height, width = prediction_np.shape
    for left_label, right_label in organ_pairs:
        organ_mask = (prediction_np == left_label) | (prediction_np == right_label)
        postprocessed_prediction_np = process_left_right_organ_pair(
            postprocessed_prediction_np, organ_mask, left_label, right_label,
            is_left_right_flipped, threshold_x, width
        )
    postprocessed_prediction_sitk = sitk.GetImageFromArray(postprocessed_prediction_np)
    postprocessed_prediction_sitk.CopyInformation(prediction_sitk)
    return postprocessed_prediction_sitk


def max_connected_domain(itk_mask):
    cc_filter = sitk.ConnectedComponentImageFilter()
    cc_filter.SetFullyConnected(True)
    output_mask = cc_filter.Execute(itk_mask)
    lss_filter = sitk.LabelShapeStatisticsImageFilter()
    lss_filter.Execute(output_mask)
    num_connected_label = cc_filter.GetObjectCount()
    area_max_label = 0
    area_max = 0
    for i in range(1, num_connected_label + 1):
        area = lss_filter.GetNumberOfPixels(i)
        if area > area_max:
            area_max_label = i
            area_max = area
    np_output_mask = sitk.GetArrayFromImage(output_mask)
    res_mask = np.zeros_like(np_output_mask)
    res_mask[np_output_mask == area_max_label] = 1
    return res_mask


def postprocess_connected_components(prediction_np):
    processed_prediction_np = np.zeros_like(prediction_np, dtype=prediction_np.dtype)
    unique_labels = np.unique(prediction_np)
    for label in unique_labels:
        if label == 0:
            continue
        organ_mask = np.zeros_like(prediction_np, dtype=prediction_np.dtype)
        organ_mask[prediction_np == label] = 1
        organ_img = sitk.GetImageFromArray(organ_mask)
        res_mask = max_connected_domain(organ_img)
        processed_prediction_np[res_mask != 0] = label
    return processed_prediction_np


def merge_organ_labels(cca_result, lr_result, original_result, organ_config):
    merged_result = np.zeros_like(original_result, dtype=np.int32)
    for label in organ_config['cca_labels']:
        merged_result[cca_result == label] = label
    for label in organ_config['lr_labels']:
        merged_result[lr_result == label] = label
    for label in organ_config['original_labels']:
        merged_result[original_result == label] = label
    return merged_result


# ======================== MODIFIED FUNCTION V3: 核心处理函数修改 ========================
def process_single_file(input_path, output_dir, model, device, args, monitor, transform):
    """
    处理单个"案例"（文件或DICOM目录）的推理和后处理。
    V3: 从 MONAI transform 的输出中获取元数据，使其对输入格式不敏感。
    """
    print(f"Processing case: {input_path}")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    try:
        # --- 数据预处理 ---
        # 现在，无论是.nii.gz文件还是DICOM目录，都由transform统一处理
        print("Starting data preprocessing with MONAI...")
        data_dict = transform({"image": input_path})

        # --- 从 MONAI 的输出中提取元数据，而不是用 nib.load ---
        # 注意：DICOM 场景下 meta 不是批次维度，不要 [0]
        meta = data_dict["image_meta_dict"]
        original_affine = meta.get("original_affine")
        if isinstance(original_affine, torch.Tensor):
            original_affine = original_affine.numpy()
        elif isinstance(original_affine, np.ndarray):
            pass
        else:
            # 某些 reader 可能没有 original_affine，用 affine 兜底
            original_affine = meta.get("affine")
            if isinstance(original_affine, torch.Tensor):
                original_affine = original_affine.numpy()

        spatial_shape = meta.get("spatial_shape")
        if isinstance(spatial_shape, torch.Tensor):
            spatial_shape = tuple(spatial_shape.numpy().tolist())
        elif isinstance(spatial_shape, np.ndarray):
            spatial_shape = tuple(spatial_shape.tolist())
        elif isinstance(spatial_shape, (list, tuple)):
            spatial_shape = tuple(spatial_shape)
        else:
            # 兜底：从张量本身读取
            spatial_shape = tuple(data_dict["image"].shape[-3:])
        original_shape = spatial_shape

        input_tensor = data_dict["image"].unsqueeze(0).to(device)
        monitor.log_memory(1, "Single_Case_Data_Loaded")

        # --- 推理 ---
        print("Starting inference...")
        with torch.no_grad():
            outputs = sliding_window_inference(
                input_tensor, (args.roi_x, args.roi_y, args.roi_z),
                args.sw_batch_size, model, overlap=args.infer_overlap, mode="constant"
            )

        outputs = torch.softmax(outputs, 1).cpu().numpy()
        outputs = np.argmax(outputs, axis=1).astype(np.uint8)[0]
        # 使用加载后得到的原始shape进行重采样
        outputs = resample_3d(outputs, original_shape)
        print("-----------------------------------------------------------------------------")
        print(outputs.shape)
        monitor.log_memory(1, "Single_Case_Inference_Complete")

        # --- 生成基础文件名 ---
        if os.path.isdir(input_path):
            base_name = os.path.basename(os.path.normpath(input_path))
        else:
            base_name = os.path.splitext(os.path.basename(input_path))[0].replace(".nii", "")

        # --- 后处理 (逻辑不变) ---
        if args.enable_postprocess:
            print("Starting post-processing...")
            monitor.log_memory(1, "Single_Case_PostProcess_Start")

            try:
                # 为了进行 LR 后处理需要 ITK 图像，这里使用 numpy -> ITK，并写入空间信息
                raw_prediction_sitk = sitk.GetImageFromArray(outputs.astype(np.uint8))
                # 从 meta 恢复 spacing / origin / direction（若存在）
                spacing = meta.get("pixdim") or meta.get("spacing")
                if isinstance(spacing, torch.Tensor):
                    spacing = spacing.numpy().tolist()
                origin = meta.get("origin")
                if isinstance(origin, torch.Tensor):
                    origin = origin.numpy().tolist()
                direction = meta.get("direction")
                if isinstance(direction, torch.Tensor):
                    direction = direction.numpy().tolist()
                if spacing is not None:
                    raw_prediction_sitk.SetSpacing(tuple(spacing))
                if origin is not None:
                    raw_prediction_sitk.SetOrigin(tuple(origin))
                if direction is not None:
                    raw_prediction_sitk.SetDirection(tuple(direction))
                organ_pairs = [(7, 8), (11, 12), (13, 14), (15, 16), (19, 20)]
                organ_config = {
                    'cca_labels': [4, 5, 9, 10],
                    'lr_labels': [7, 8, 11, 12, 13, 14, 15, 16, 19, 20],
                    'original_labels': [1, 2, 3, 6, 17, 18, 21, 22, 23, 24]
                }

                original_outputs_np = outputs
                cca_result_np = original_outputs_np
                lr_result_np = original_outputs_np

                if args.postprocess_mode in ["all", "cca_only"]:
                    cca_result_np = postprocess_connected_components(original_outputs_np)
                    print("CCA post-processing completed")

                if args.postprocess_mode in ["all", "lr_only"]:
                    lr_processed_sitk = postprocess_left_right_organs(raw_prediction_sitk, organ_pairs)
                    lr_result_np = sitk.GetArrayFromImage(lr_processed_sitk)
                    print("LR post-processing completed")

                if args.postprocess_mode == "all":
                    final_result_np = merge_organ_labels(cca_result_np, lr_result_np, original_outputs_np, organ_config)
                elif args.postprocess_mode == "cca_only":
                    final_result_np = cca_result_np
                elif args.postprocess_mode == "lr_only":
                    final_result_np = lr_result_np
                else:
                    final_result_np = original_outputs_np
                seg_for_export = final_result_np
                monitor.log_memory(1, "Single_Case_PostProcess_Complete")

            except Exception as e:
                print(f"Error in post-processing: {e}")
                traceback.print_exc()
                seg_for_export = outputs

        else:
            seg_for_export = outputs

        # --- 保存结果 ---
        if os.path.isdir(input_path) and is_dicom_series_dir(input_path):
            # 保存为 RTSTRUCT DICOM
            try:
                label_map = load_label_names_from_json(args)
                rtstruct_path = os.path.join(output_dir, f"{base_name}_rtstruct.dcm")
                # --- 核心修改部分 ---
                # 1. 确保分割结果的维度顺序为 (Z, Y, X)
                # 目前的形状是 (X, Y, Z)，需要转置
                print(f"Original segmentation shape (X, Y, Z): {seg_for_export.shape}")
                # seg_for_export = np.transpose(seg_for_export, (2, 1, 0))
                # print(f"Transposed segmentation shape (Z, Y, X): {seg_for_export.shape}")
                # 在保存 RTSTRUCT 之前加入
                vals, cnts = np.unique(seg_for_export, return_counts=True)
                print("Unique labels before export:", dict(zip(vals.tolist(), cnts.tolist())))
                # 2. 将转置后的正确维度数据传递给 save_rtstruct_from_segmentation
                save_rtstruct_from_segmentation(input_path, seg_for_export.astype(np.uint8), label_map, rtstruct_path)
                print(f"Saved RTSTRUCT to: {rtstruct_path}")
            except Exception as e:
                print(f"Error saving RTSTRUCT: {e}")
                traceback.print_exc()
                # 退化为保存 NIfTI 以免丢失结果
                fallback_path = os.path.join(output_dir, f"{base_name}_final.nii.gz")
                nib.save(nib.Nifti1Image(seg_for_export.astype(np.uint8), original_affine), fallback_path)
                print(f"Fallback saved NIfTI to: {fallback_path}")
        else:
            # 非 DICOM 输入，仍保存为 NIfTI
            final_output_path = os.path.join(output_dir, f"{base_name}_final.nii.gz")
            nib.save(nib.Nifti1Image(seg_for_export.astype(np.uint8), original_affine), final_output_path)
            print(f"Saved final result to: {final_output_path}")

        print(f"Successfully processed: {input_path}")
        return True

    except Exception as e:
        print(f"Error processing case {input_path}: {e}")
        traceback.print_exc()
        return False


# ===================================================================================

def get_image_files_from_folder(folder_path):
    supported_extensions = ['.nii.gz', '.nii', '.nifti']
    image_files = []
    if not os.path.exists(folder_path):
        print(f"Error: Input folder {folder_path} does not exist")
        return []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            for ext in supported_extensions:
                if filename.lower().endswith(ext):
                    image_files.append(file_path)
                    break
    return sorted(image_files)


def process_custom_batch(input_folder, output_folder, model, device, args, monitor, transform):
    print(f"Processing custom batch from folder: {input_folder}")
    print(f"Output folder: {output_folder}")

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_files = get_image_files_from_folder(input_folder)

    if not image_files:
        print(f"No supported image files found in {input_folder}")
        return False

    print(f"Found {len(image_files)} image files to process")

    if args.max_samples != -1:
        image_files = image_files[:args.max_samples]
        print(f"Limited to {len(image_files)} files due to max_samples={args.max_samples}")

    successful_count = 0
    total_count = len(image_files)

    for i, input_file in enumerate(image_files):
        file_num = i + 1
        print(f"\n{'=' * 60}")
        print(f"Processing file {file_num}/{total_count}: {os.path.basename(input_file)}")
        monitor.log_memory(file_num, f"Batch_File_{file_num}_Start")
        try:
            success = process_single_file(input_file, output_folder, model, device, args, monitor, transform)
            if success:
                successful_count += 1
                print(f"✅ Successfully processed file {file_num}/{total_count}")
            else:
                print(f"❌ Failed to process file {file_num}/{total_count}")
            monitor.log_memory(file_num, f"Batch_File_{file_num}_Complete")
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
        print("🎉 All files processed successfully!")
    elif successful_count > 0:
        print(f"⚠️  {total_count - successful_count} files failed to process")
    else:
        print("❌ No files were processed successfully")
    return successful_count > 0


# ======================== NEW FUNCTION: 检查是否为DICOM目录 ========================
def is_dicom_series_dir(path):
    """检查目录是否包含 .dcm 文件"""
    if not os.path.isdir(path):
        return False
    for filename in os.listdir(path):
        if filename.lower().endswith(".dcm"):
            return True
    return False


# ===================================================================================

# ======================== NEW: RTSTRUCT 辅助函数 ========================
def load_label_names_from_json(args):
    """从数据集 JSON 读取标签编号与英文名映射，返回 {int_label: name}。若失败则返回空字典。"""
    try:
        json_path = os.path.join(args.data_dir, args.json_list)
        data = read_json_file(json_path)
        labels = data.get("labels", {})
        # labels 字段通常是 {"0": "background", "1": "organ1", ...}
        label_map = {}
        for k, v in labels.items():
            try:
                idx = int(k)
                label_map[idx] = str(v)
            except Exception:
                continue
        return label_map
    except Exception:
        return {}


def get_default_color_for_index(index):
    """给每个 ROI 一个可区分的颜色 (RGB 0-255)。"""
    palette = [
        [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
        [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 190],
        [0, 128, 128], [230, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
        [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128]
    ]
    return palette[index % len(palette)]


def save_rtstruct_from_segmentation(dicom_dir, seg_np, label_name_map, out_path, seg_meta=None):
    """
    使用 rt-utils 将多器官分割结果 (zyx, int labels) 保存为 RTSTRUCT DICOM。
    - dicom_dir: 原 DICOM 序列目录
    - seg_np: 分割结果, 形状 (Z,Y,X), 值为 {0..N}，0 为背景
    - label_name_map: {int_label: name}
    - out_path: 输出 RTSTRUCT .dcm 路径
    """
    if RTStructBuilder is None:
        raise RuntimeError("rt-utils is not installed. Please install with: pip install rt-utils")

    # 使用 create_new 从原始影像序列新建一个 RTSTRUCT
    rtstruct = RTStructBuilder.create_new(dicom_series_path=dicom_dir)

    # 读取参考 DICOM 体数据，获取目标几何（spacing/origin/direction/size）
    # 选择切片数最多的 series 作为参考
    series_reader = sitk.ImageSeriesReader()
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(dicom_dir)
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in {dicom_dir}")
    max_len = -1
    chosen_files = None
    for sid in series_ids:
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_dir, sid)
        if len(files) > max_len:
            max_len = len(files)
            chosen_files = files
    series_reader.SetFileNames(chosen_files)
    dicom_image = series_reader.Execute()

    # # 将分割转换为 ITK 图像并尽量设置它的几何
    # seg_sitk = sitk.GetImageFromArray(seg_np.astype(np.uint8))  # z,y,x
    # if seg_meta is not None:
    #     spacing = seg_meta.get("pixdim") or seg_meta.get("spacing")
    #     if isinstance(spacing, torch.Tensor):
    #         spacing = spacing.numpy().tolist()
    #     origin = seg_meta.get("origin")
    #     if isinstance(origin, torch.Tensor):
    #         origin = origin.numpy().tolist()
    #     direction = seg_meta.get("direction")
    #     if isinstance(direction, torch.Tensor):
    #         direction = direction.numpy().tolist()
    #     if spacing is not None:
    #         seg_sitk.SetSpacing(tuple(spacing))
    #     if origin is not None:
    #         seg_sitk.SetOrigin(tuple(origin))
    #     if direction is not None:
    #         seg_sitk.SetDirection(tuple(direction))
    #
    # # 重采样到参考 DICOM 几何（最近邻）
    # resampled_seg = sitk.Resample(
    #     seg_sitk,
    #     dicom_image,
    #     sitk.Transform(),
    #     sitk.sitkNearestNeighbor,
    #     0,
    #     sitk.sitkUInt8,
    # )
    # # resampled_np = sitk.GetArrayFromImage(resampled_seg)
    # print("-----------------------------------------------------------")
    # print("seg_np")
    # print(np.shape(seg_np))
    # print(f"Original resampled_np segmentation shape (Z, Y, X): {resampled_np.shape}")
    # resampled_np = np.transpose(resampled_np, (1, 2, 0))
    # print(f"Transposed resampled_np segmentation shape (X, Y, Z): {resampled_np.shape}")
    # print("resampled_np")
    # print(np.shape(resampled_np))
    # print(np.unique(resampled_np))

    unique_labels = [l for l in np.unique(seg_np).tolist() if l != 0]
    print(unique_labels)
    # seg_np = np.transpose(seg_np, (1, 0, 2))
    added_names = set()
    for idx, label_value in enumerate(sorted(unique_labels)):
        roi_mask = (seg_np == label_value)
        if not np.any(roi_mask):
            continue
        roi_name = label_name_map.get(label_value, f"Label_{label_value}")
        # 2) 名称去重
        roi_name = label_name_map.get(label_value, f"Label_{label_value}")
        if roi_name in added_names:
            roi_name = f"{roi_name}_{label_value}"
        added_names.add(roi_name)
        # 尝试传入颜色，若无效则不传递颜色使用默认
        try:
            color = get_default_color_for_index(idx)
            # color = [int(color[0]), int(color[1]), int(color[2])]
            rtstruct.add_roi(mask=roi_mask.astype(bool), color=color, name=roi_name)
        except Exception:
            rtstruct.add_roi(mask=roi_mask.astype(bool), name=roi_name)
            print("{roi_name} no color set")
        print(f"Added ROI: {roi_name}, voxels={int(roi_mask.sum())}")

    # 保存为单个 RTSTRUCT DICOM 文件
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rtstruct.save(out_path)
    return out_path


# ======================================================================

# ======================== MODIFIED FUNCTION V2: 增强输入模式检测 ========================
def detect_processing_mode(args):
    has_io_params = bool(args.input and args.output)
    if not has_io_params:
        return "json_batch"
    if not os.path.exists(args.input):
        return f"Error: Input path '{args.input}' does not exist"
    if os.path.isfile(args.input):
        return "single_file"
    elif os.path.isdir(args.input):
        # 目录检查：是DICOM序列还是NIfTI批处理
        if is_dicom_series_dir(args.input):
            return "dicom_series"
        else:
            return "custom_batch"
    else:
        return f"Error: Input path '{args.input}' is neither a file nor a directory"


# ===================================================================================

def main():
    args = parser.parse_args()
    args.test_mode = True

    # 检查 pydicom
    if pydicom is None:
        print("Error: pydicom library is required to process DICOM files but it is not installed.")
        sys.exit(1)

    print("Checking system resources...")
    if not check_system_resources():
        print("Failed to check system resources, but continuing...")

    monitor = MemoryMonitor()
    device = torch.device('cuda:1')
    print(f"Using device: {device}")
    torch.set_num_threads(4)
    print(f"PyTorch threads: {torch.get_num_threads()}")
    monitor.log_memory(0, "Initialization")

    mode = detect_processing_mode(args)
    if mode == "single_file":
        print("Single file (.nii.gz) processing mode")
        return process_single_file_mode(args, device, monitor)
    # --- 新增模式处理 ---
    elif mode == "dicom_series":
        print("DICOM series processing mode")
        return process_dicom_series_mode(args, device, monitor)
    # --- ---
    elif mode == "custom_batch":
        print("Custom batch (folder of .nii.gz) processing mode")
        return process_custom_batch_mode(args, device, monitor)
    elif mode == "json_batch":
        print("JSON batch processing mode")
        return process_batch_mode(args, device, monitor)
    else:
        print(f"Error: {mode}")
        return False


def process_single_file_mode(args, device, monitor):
    """
    单个NIfTI文件处理模式
    """
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} does not exist")
        return False

    model = load_model(args, device, monitor)
    if model is None:
        return False

    # 创建默认的预处理管道 (用于 .nii.gz)
    transform = create_inference_transform(args)
    success = process_single_file(args.input, args.output, model, device, args, monitor, transform)

    if success:
        print("Single file processing completed successfully!")
    else:
        print("Single file processing failed!")
    return success


# ======================== NEW FUNCTION: DICOM序列处理模式 ========================
def process_dicom_series_mode(args, device, monitor):
    """
    单个DICOM序列文件夹处理模式
    """
    if not os.path.exists(args.input):
        print(f"Error: Input DICOM folder {args.input} does not exist")
        return False

    model = load_model(args, device, monitor)
    if model is None:
        return False

    # 使用 DICOM 专用的预处理管道，避免改变几何
    transform = create_inference_transform_dicom(args)
    # 复用 process_single_file 函数，它现在是通用的
    success = process_single_file(args.input, args.output, model, device, args, monitor, transform)

    if success:
        print("DICOM series processing completed successfully!")
    else:
        print("DICOM series processing failed!")
    return success


# ===================================================================================

def process_custom_batch_mode(args, device, monitor):
    """
    自定义批量处理模式 (处理一个文件夹内的多个 .nii.gz 文件)
    """
    if not os.path.exists(args.input):
        print(f"Error: Input folder {args.input} does not exist")
        return False

    model = load_model(args, device, monitor)
    if model is None:
        return False

    # 创建默认的预处理管道 (用于 .nii.gz)
    transform = create_inference_transform(args)
    success = process_custom_batch(args.input, args.output, model, device, args, monitor, transform)

    if success:
        print("Custom batch processing completed successfully!")
    else:
        print("Custom batch processing failed!")
    return success


def load_model(args, device, monitor):
    pretrained_dir = args.pretrained_dir
    model_name = args.pretrained_model_name
    pretrained_pth = os.path.join(pretrained_dir, model_name)
    print(f"Loading model from: {pretrained_pth}")
    monitor.log_memory(0, "Before_Model_Load")
    try:
        model = SwinUNETR(
            img_size=(args.roi_x, args.roi_y, args.roi_z),
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            feature_size=args.feature_size,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            use_checkpoint=args.use_checkpoint,
        )
        model_dict = torch.load(pretrained_pth, map_location=device)["state_dict"]
        model.load_state_dict(model_dict)
        model.eval()
        model.to(device)
        print("Model loaded successfully")
        monitor.log_memory(0, "After_Model_Load")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        traceback.print_exc()
        return None


# process_batch_mode 函数保持不变...
def process_batch_mode(args, device, monitor):
    """
    批量处理模式（原有功能，使用data_utils.py）
    """
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    en_organ, ch_organ = [], []
    json_file = read_json_file(os.path.join(args.data_dir, args.json_list))
    organ_dict_en = json_file["labels"]
    organ_dict_ch = json_file["labels_ch"]
    for k in organ_dict_en: en_organ.append(organ_dict_en[k])
    for k in organ_dict_ch: ch_organ.append(organ_dict_ch[k])
    for row, value in enumerate(en_organ, start=1): sheet.cell(row=row, column=1, value=value)
    for row, value in enumerate(ch_organ, start=1): sheet.cell(row=row, column=2, value=value)

    output_directory = "./outputs/" + args.exp_name
    predict_path = os.path.join(output_directory, "predict_cpu_safe")
    if not os.path.exists(predict_path):
        os.makedirs(predict_path)

    if args.enable_postprocess:
        postprocess_path = os.path.join(output_directory, "predict_final")
        if not os.path.exists(postprocess_path):
            os.makedirs(postprocess_path)

    val_loader = get_loader(args)
    model = load_model(args, device, monitor)
    if model is None:
        return False

    with torch.no_grad():
        max_samples = len(val_loader) if args.max_samples == -1 else min(args.max_samples, len(val_loader))
        print(f"Processing {max_samples} samples out of {len(val_loader)} total samples")

        for i, batch in enumerate(val_loader):
            if i >= max_samples:
                print(f"Reached maximum samples limit ({max_samples}), stopping...")
                break

            batch_num = i + 1
            print(f"\n{'=' * 60}")
            print(f"Processing batch {batch_num}/{max_samples}")
            monitor.log_memory(batch_num, "Start")

            try:
                val_inputs, val_labels = (batch["image"].to(device), batch["label"].to(device))
                monitor.log_memory(batch_num, "Data_Loaded")

                original_affine = batch["label_meta_dict"]["affine"][0].numpy()
                img_name = os.path.basename(batch["image_meta_dict"]["filename_or_obj"][0])
                target_shape = val_labels.shape[2:]

                print(f"Inference on case {img_name}")
                print(f"Input shape: {val_inputs.shape}, Target shape: {target_shape}")

                if not monitor.log_memory(batch_num, "Before_Inference"):
                    print("⚠️  Memory usage too high, skipping this batch...")
                    continue

                start_time = time.time()
                val_outputs = sliding_window_inference(
                    val_inputs,
                    (args.roi_x, args.roi_y, args.roi_z),
                    args.sw_batch_size,
                    model,
                    overlap=args.infer_overlap,
                    mode="constant"
                )
                inference_time = time.time() - start_time
                monitor.log_memory(batch_num, "Inference_Complete")
                print(f"Inference completed in {inference_time:.2f} seconds")

                val_outputs = torch.softmax(val_outputs, 1).cpu().numpy()
                val_outputs = np.argmax(val_outputs, axis=1).astype(np.uint8)[0]
                val_labels = val_labels.cpu().numpy()[0, 0, :, :, :]
                val_outputs = resample_3d(val_outputs, target_shape)
                monitor.log_memory(batch_num, "Post_Processing_Complete")

                output_path = os.path.join(predict_path, img_name)
                nib.save(nib.Nifti1Image(val_outputs.astype(np.uint8), original_affine), output_path)
                print(f"Saved prediction to: {output_path}")
                monitor.log_memory(batch_num, "Saved")

                if args.enable_postprocess:
                    print("Starting post-processing...")
                    monitor.log_memory(batch_num, "PostProcess_Start")

                    try:
                        organ_pairs = [(7, 8), (11, 12), (13, 14), (15, 16), (19, 20)]
                        organ_config = {
                            'cca_labels': [4, 5, 9, 10],
                            'lr_labels': [7, 8, 11, 12, 13, 14, 15, 16, 19, 20],
                            'original_labels': [1, 2, 3, 6, 17, 18, 21, 22, 23, 24]
                        }
                        if args.postprocess_mode in ["all", "cca_only"]:
                            cca_result = postprocess_connected_components(val_outputs)
                            print("CCA post-processing completed")
                        if args.postprocess_mode in ["all", "lr_only"]:
                            lr_result = postprocess_left_right_organs(val_outputs, organ_pairs)
                            print("LR post-processing completed")
                        if args.postprocess_mode == "all":
                            final_result = merge_organ_labels(cca_result, lr_result, val_outputs, organ_config)
                        elif args.postprocess_mode == "cca_only":
                            final_result = cca_result
                        elif args.postprocess_mode == "lr_only":
                            final_result = lr_result
                        else:
                            final_result = val_outputs
                        final_output_path = os.path.join(postprocess_path, img_name)
                        nib.save(nib.Nifti1Image(final_result.astype(np.uint8), original_affine), final_output_path)
                        print(f"Saved final post-processed result to: {final_output_path}")
                        monitor.log_memory(batch_num, "PostProcess_Complete")

                    except Exception as e:
                        print(f"Error in post-processing: {e}")
                        traceback.print_exc()
                        final_output_path = os.path.join(postprocess_path, img_name)
                        nib.save(nib.Nifti1Image(val_outputs.astype(np.uint8), original_affine), final_output_path)
                        print(f"Post-processing failed, saved original result to: {final_output_path}")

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