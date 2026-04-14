import pydicom
import numpy as np
import matplotlib.pyplot as plt
import os
import random

# 定义颜色列表，用于区分不同的器官 (ROI)
COLORS = ['r', 'g', 'b', 'c', 'm', 'y', 'orange', 'purple', 'brown', 'pink', 'teal']


def get_ct_series(dicom_dir):
    """加载并按Z轴排序CT序列，并返回数据集列表和Z坐标映射字典。"""
    datasets = []
    # 遍历文件夹中的所有文件
    for f in os.listdir(dicom_dir):
        filepath = os.path.join(dicom_dir, f)
        try:
            ds = pydicom.dcmread(filepath, force=True)
            # 确保是 CT 图像且包含 ImagePositionPatient 标签
            if ds.Modality == 'CT' and hasattr(ds, 'ImagePositionPatient'):
                datasets.append(ds)
        except Exception:
            continue

    if not datasets:
        return None, None

    # 按 Z 坐标排序
    datasets.sort(key=lambda x: x.ImagePositionPatient[2])

    # 创建 Z 坐标到数据集对象的映射，使用 Z 坐标作为键
    # 我们对 Z 坐标进行四舍五入到小数点后两位以应对浮点数精度
    z_map = {round(ds.ImagePositionPatient[2], 2): ds for ds in datasets}

    return datasets, z_map


def convert_contour_to_pixel(contour_data, ct_slice):
    """将物理坐标转换为体素坐标。"""
    image_position = ct_slice.ImagePositionPatient  # (X0, Y0, Z0) 图像左上角物理坐标
    pixel_spacing = ct_slice.PixelSpacing  # (Row Spacing, Column Spacing) 即 (Y, X)

    # ContourData 是 (X, Y, Z) 的物理坐标 (mm)
    x_coords_mm = contour_data[:, 0]
    y_coords_mm = contour_data[:, 1]

    # 核心转换公式： Voxel = (Physical - Origin) / Spacing
    x_coords_pixel = (x_coords_mm - image_position[0]) / pixel_spacing[1]
    y_coords_pixel = (y_coords_mm - image_position[1]) / pixel_spacing[0]

    return x_coords_pixel, y_coords_pixel


def verify_rtstruct_and_save_images(rtstruct_path, dicom_dir, output_dir, max_slices=5):
    """
    加载RTSTRUCT，在多个切片上绘制所有器官轮廓，将图例外置，并自动保存图片到指定文件夹。
    """

    # 1. 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出文件夹: {output_dir}")

    print(f"开始加载 CT 图像并准备几何信息...")
    ct_datasets, ct_z_map = get_ct_series(dicom_dir)
    if ct_datasets is None:
        print("错误：未找到 CT 图像或 DICOM 目录无效。")
        return

    # 2. 加载 RTSTRUCT 文件
    rt_dataset = pydicom.dcmread(rtstruct_path)

    # 3. 收集所有器官的轮廓数据，按 Z 坐标分组
    slice_contours = {}

    for i, roi_contour_sequence in enumerate(rt_dataset.ROIContourSequence):
        roi_number = roi_contour_sequence.ReferencedROINumber

        # 查找器官名称
        roi_name = next(
            (s.ROIName for s in rt_dataset.StructureSetROISequence if s.ROINumber == roi_number),
            f"ROI_{roi_number}"
        )
        color = COLORS[i % len(COLORS)]

        if not hasattr(roi_contour_sequence, 'ContourSequence'):
            continue

        for contour in roi_contour_sequence.ContourSequence:
            contour_data = np.array(contour.ContourData).reshape(-1, 3)
            contour_z_raw = contour_data[0, 2]  # 轮廓点的 Z 坐标

            # 匹配最接近的 CT 切片
            contour_z_rounded = round(contour_z_raw, 2)

            if contour_z_rounded in ct_z_map:
                ct_slice = ct_z_map[contour_z_rounded]

                # 转换轮廓到像素坐标
                x_pixel, y_pixel = convert_contour_to_pixel(contour_data, ct_slice)

                # 存储数据
                if contour_z_rounded not in slice_contours:
                    slice_contours[contour_z_rounded] = {}

                if roi_name not in slice_contours[contour_z_rounded]:
                    slice_contours[contour_z_rounded][roi_name] = []

                slice_contours[contour_z_rounded][roi_name].append({
                    'x': x_pixel,
                    'y': y_pixel,
                    'color': color
                })
            else:
                pass  # 忽略未匹配的轮廓

    # 4. 选择代表性切片进行可视化
    if not slice_contours:
        print("未找到任何可匹配到 CT 图像的轮廓。")
        return

    all_z_coords = sorted(slice_contours.keys())

    # 策略：均匀选择 max_slices 个切片
    step = max(1, len(all_z_coords) // max_slices)
    selected_z_coords = all_z_coords[::step][:max_slices]
    if all_z_coords and all_z_coords[-1] not in selected_z_coords:
        selected_z_coords.append(all_z_coords[-1])
    selected_z_coords = list(dict.fromkeys(selected_z_coords))

    print(f"\n找到 {len(all_z_coords)} 个包含轮廓的切片，将绘制其中 {len(selected_z_coords)} 个代表性切片...")

    # 5. 可视化和保存
    for z_coord in selected_z_coords:
        ct_slice = ct_z_map[z_coord]
        ct_image = ct_slice.pixel_array

        pos = ct_slice.ImagePositionPatient
        spacing = ct_slice.PixelSpacing

        # 增加 figsize 宽度，为图例留出空间
        fig, ax = plt.subplots(figsize=(12, 10))

        ax.imshow(ct_image, cmap=plt.cm.gray)

        legend_handles = []

        # 绘制所有器官的轮廓
        for roi_name, contours in slice_contours[z_coord].items():
            # 仅为每个 ROI 绘制一次图例
            is_legend_added = False
            for contour_set in contours:
                h, = ax.plot(contour_set['x'], contour_set['y'],
                             color=contour_set['color'],
                             linewidth=2,
                             label=roi_name if not is_legend_added else "_nolegend_")
                if not is_legend_added:
                    legend_handles.append(h)
                    is_legend_added = True

        ax.set_title(f"CT Slice Z={z_coord:.2f}mm - All ROIs")
        ax.set_xlabel(f"Columns (X), X0={pos[0]:.2f}mm")
        ax.set_ylabel(f"Rows (Y), Y0={pos[1]:.2f}mm")

        # 【图例外置】使用 bbox_to_anchor 将图例放置在绘图区域右侧外
        ax.legend(handles=legend_handles,
                  loc='upper left',
                  bbox_to_anchor=(1.05, 1),  # 放置在 axes 坐标 (1.05, 1) 处
                  fontsize='small')

        ax.grid(True)

        # 自动调整，确保图例和标题不会被裁切
        plt.tight_layout()

        # 【自动保存】
        filename = f"slice_Z_{z_coord:.2f}_mm.png"
        save_path = os.path.join(output_dir, filename)
        fig.savefig(save_path)
        plt.close(fig)  # 关闭图形，释放内存

        print(f"   -> 已保存: {save_path}")


# --- 替换为您的文件路径进行测试 ---
dicom_dir = "/media/user_gou/ElementsZHR/XJ_2ed_data_20250715/XJ_xiaohuadao_DCMdata_20250715/Dingxiaosheng/20250707/1.2.156.112605.189250948013377.250707030202.3.9212.152659"
rtstruct_path = "/media/user_gou/1c618aae-7fec-430d-8c2e-05c8b44404ed/pelvic_spacing_cpuset/outputs/terminal3_dcm2dcm/1.2.156.112605.189250948013377.250707030202.3.9212.152659_rtstruct.dcm"
output_dir = "/media/user_gou/1c618aae-7fec-430d-8c2e-05c8b44404ed/pelvic_spacing_cpuset/outputs/terminal3_dcm2dcm/RTSTRUCT_Verification_Images"  # 设定输出文件夹名称

verify_rtstruct_and_save_images(rtstruct_path, dicom_dir, output_dir, max_slices=8)


def extract_dicom_geometry_tags(dicom_dir, rtstruct_path):
    """
    提取原始 CT 序列和 RTSTRUCT 文件的关键几何信息。
    """

    # ----------------------------------------------------
    # 1. 提取原始 CT 序列的几何信息 (从第一张切片读取)
    # ----------------------------------------------------

    print("================ 原始 CT 序列几何信息 ================")

    ct_files = [os.path.join(dicom_dir, f) for f in os.listdir(dicom_dir)]

    # 尝试读取第一个有效的 CT 文件
    ct_ds = None
    for f in ct_files:
        try:
            ds = pydicom.dcmread(f, force=True)
            if ds.Modality == 'CT':
                ct_ds = ds
                break
        except Exception:
            continue

    if ct_ds is None:
        print("错误：未能在目录中找到有效的 CT 图像文件。")
        return

    # 提取关键标签
    try:
        # Image Position (Patient) (0020,0032): 图像左上角 (0, 0) 的物理坐标 (X0, Y0, Z0)。
        pos = ct_ds.ImagePositionPatient
        print(f"1. Image Position (Patient) (X0, Y0, Z0, 毫米): {pos}")

        # Pixel Spacing (0028,0030): 像素的物理间距 (行间距Y, 列间距X)。
        spacing = ct_ds.PixelSpacing
        print(f"2. Pixel Spacing (Y, X, 毫米): {spacing}")

        # Image Orientation (Patient) (0020,0037): 图像 X 轴和 Y 轴的方向向量。
        # V1[0,1,2]是行（X轴）的方向向量，V2[0,1,2]是列（Y轴）的方向向量。
        orientation = ct_ds.ImageOrientationPatient
        v1 = np.round(orientation[0:3], 3)
        v2 = np.round(orientation[3:6], 3)
        print(f"3. Image Orientation (Patient):")
        print(f"   - X 轴方向向量 (V1): {v1} (Row)")
        print(f"   - Y 轴方向向量 (V2): {v2} (Column)")

        # Frame of Reference UID (0020,0052): 定义了坐标系的唯一标识。
        frame_uid = ct_ds.FrameOfReferenceUID
        print(f"4. Frame of Reference UID (坐标系标识): {frame_uid}")

    except AttributeError as e:
        print(f"CT 文件缺少关键 DICOM 标签: {e}")
        return

    # ----------------------------------------------------
    # 2. 提取 RTSTRUCT 文件的引用信息
    # ----------------------------------------------------

    print("\n================ RTSTRUCT 文件引用信息 ================")

    try:
        rt_ds = pydicom.dcmread(rtstruct_path)
    except Exception as e:
        print(f"错误：无法读取 RTSTRUCT 文件: {e}")
        return

    # 提取 RTSTRUCT 中的坐标系引用
    try:
        # Referenced Frame of Reference UID (0024,0050): 引用 CT 序列的坐标系。
        ref_frame_uid = rt_ds.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID
        print(f"1. Referenced Frame of Reference UID: {ref_frame_uid}")

        # 验证 UID 是否一致
        if ref_frame_uid == frame_uid:
            print(f"   -> 状态：坐标系引用 UID 一致。")
        else:
            print(f"   -> 状态：警告！坐标系引用 UID 不一致。这会导致配准失败。")

        # 引用 CT 序列的 Series Instance UID
        referenced_series_uid = rt_ds.ReferencedFrameOfReferenceSequence[0] \
            .RTReferencedStudySequence[0] \
            .RTReferencedSeriesSequence[0] \
            .SeriesInstanceUID

        print(f"2. Referenced Series UID: {referenced_series_uid}")
        print(f"   (需要与原始 CT 序列的 SeriesInstanceUID (0020,000E) 匹配)")

    except AttributeError as e:
        print(f"RTSTRUCT 文件缺少关键引用序列: {e}")

# --- 替换为您的文件路径进行测试 ---
# rtstruct_path = "您的分割结果文件.dcm"
# dicom_dir = "包含原始CT切片的文件夹"
# extract_dicom_geometry_tags(dicom_dir, rtstruct_path)