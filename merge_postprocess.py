import os

import SimpleITK as sitk
import numpy as np
import nibabel as nib


def get_left_right_orientation(image_sitk):
    """
    根据图像的方向矩阵推断左右方向。

    参数:
    - image_sitk: SimpleITK 图像对象。

    返回:
    - is_left_right_flipped: 布尔值，True表示图像左右方向颠倒。
    """
    direction = image_sitk.GetDirection()
    # 方向矩阵的第0列、第0行元素决定了x轴的方向
    is_left_right_flipped = direction[0] > 0
    return is_left_right_flipped


def process_left_right_organ_pair(prediction_np, organ_mask, left_label, right_label, is_left_right_flipped,
                                  threshold_x, width):
    """
    对左右器官进行后处理，修正标签并返回处理后的结果。

    参数:
    - prediction_np: numpy数组, 包含多器官的预测标签。
    - organ_mask: numpy数组, 包含左右器官的二值掩码。
    - left_label: int, 左侧器官的标签值。
    - right_label: int, 右侧器官的标签值。
    - is_left_right_flipped: bool, 图像左右是否颠倒。
    - threshold_x: float, 用于区分左右器官的阈值（默认为0.5，表示x轴的中点）。
    - width: int, 图像在x轴方向上的宽度。

    返回:
    - postprocessed_np: numpy数组，处理后的器官标签。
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


def postprocess_multiple_organ_pairs(prediction_sitk, organ_pairs, threshold_x=0.5):
    """
    对多个左右器官标签对进行后处理，修正分类错误而不影响其他器官标签。

    参数:
    - prediction_sitk: SimpleITK 图像, 包含多个器官的预测标签。
    - organ_pairs: list of tuples, 包含(左器官标签, 右器官标签)对的列表。
    - threshold_x: float, 用于区分左右器官的阈值（默认为0.5，表示x轴的中点）。

    返回:
    - postprocessed_prediction_sitk: SimpleITK 图像，经过修正的多器官标签图像。
    """
    # 获取预测的 numpy 数组
    prediction_np = sitk.GetArrayFromImage(prediction_sitk)
    postprocessed_prediction_np = np.copy(prediction_np)

    # 获取图像的物理方向信息，判断左右是否颠倒
    is_left_right_flipped = get_left_right_orientation(prediction_sitk)

    # 获取图像的维度
    depth, height, width = prediction_np.shape

    # 遍历每一对左右器官标签
    for left_label, right_label in organ_pairs:
        # 创建左右器官的掩膜
        organ_mask = (prediction_np == left_label) | (prediction_np == right_label)

        # 对该对左右器官进行处理
        postprocessed_prediction_np = process_left_right_organ_pair(
            postprocessed_prediction_np, organ_mask, left_label, right_label,
            is_left_right_flipped, threshold_x, width
        )

    # 将处理后的 numpy 数组转换回 SimpleITK 图像
    postprocessed_prediction_sitk = sitk.GetImageFromArray(postprocessed_prediction_np)
    postprocessed_prediction_sitk.CopyInformation(prediction_sitk)  # 保留元数据信息

    return postprocessed_prediction_sitk


def CCA_LR_main(input_path, output_path, organ_pairs, threshold_x=0.5):
    """
    主函数，用于加载、处理和保存图像。

    参数:
    - input_path: str, 输入图像文件路径。
    - output_path: str, 输出处理后图像的保存路径。
    - organ_pairs: list of tuples, 包含(左器官标签, 右器官标签)对的列表。
    - threshold_x: float, 用于区分左右器官的阈值（默认为0.5，表示x轴的中点）。
    """
    # 1. 加载图像
    print(f"Loading image from {input_path}...")
    prediction_sitk = sitk.ReadImage(input_path)

    # 2. 进行后处理
    print("Processing the organ pairs...")
    postprocessed_image = postprocess_multiple_organ_pairs(prediction_sitk, organ_pairs, threshold_x)

    # 3. 保存处理后的图像
    print(f"Saving processed image to {output_path}...")
    sitk.WriteImage(postprocessed_image, output_path)
    print("Processing completed.")


# 示例文件路径（请根据实际情况修改）
input_path = "./outputs/chest_swin_dice1CE0_zhr/predict"
output_path = "./outputs/chest_swin_dice1CE0_zhr/predict_CCA_LR"
if not os.path.exists(output_path):
    os.makedirs(output_path)
# 左右器官标签对（根据实际数据修改）
femur_organ_pairs = [
    (7, 8),  # 左股骨和右股骨
]
organ_pairs = [
    (9, 10),  # 左肾上腺和右肾上腺
    (11, 12),
    # (13, 14),
    # (15, 16),
    # (19, 20),
    # (21, 22),
    # (23, 24),
    # 可以继续添加更多器官对
]

for imgfile in os.listdir(input_path):
    input_image_path = os.path.join(input_path, imgfile)
    output_image_path = os.path.join(output_path, imgfile)
    # 执行主函数
    CCA_LR_main(input_image_path, output_image_path, organ_pairs, threshold_x=0.5)




import numpy as np
import SimpleITK as sitk
import os
import nibabel as nib


def load_nii_file(file_path):
    """
    读取 .nii.gz 文件。

    参数：
        file_path (str): .nii.gz 文件路径。

    返回：
        tuple: 包含图像数据和文件头信息的元组。
    """
    nii_img = nib.load(file_path)
    return nii_img.get_fdata(), nii_img.affine, nii_img.header


def save_nii_file(data, affine, header, output_path):
    """
    保存数据为 .nii.gz 文件。

    参数：
        data (numpy array): 要保存的图像数据。
        affine (numpy array): 仿射矩阵。
        header (nibabel header): 文件头信息。
        output_path (str): 输出文件路径。
    """
    new_img = nib.Nifti1Image(data, affine, header)
    nib.save(new_img, output_path)


def max_connected_domain(itk_mask):
    """
    获取mask中最大连通域
    :param itk_mask: SimpleITK.Image
    :return:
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

    # res_itk = sitk.GetImageFromArray(res_mask)
    # res_itk.SetOrigin(itk_mask.GetOrigin())
    # res_itk.SetSpacing(itk_mask.GetSpacing())
    # res_itk.SetDirection(itk_mask.GetDirection())

    return res_mask


# 示例：处理 .nii.gz 文件
input_file = './outputs/chest_swin_dice1CE0_zhr/predict'
output_file = './outputs/chest_swin_dice1CE0_zhr/predict_CCA2'
if not os.path.exists(output_file):
    os.makedirs(output_file)
for label_file in os.listdir(input_file):
    label_path = os.path.join(input_file, label_file)
    # 1. 读取 .nii.gz 文件
    label_image = sitk.ReadImage(label_path)
    label_array = sitk.GetArrayFromImage(label_image)
    unique_labels = np.unique(label_array)
    print(unique_labels)
    # 创建与 label_image 大小相同的空白数组，初始化为背景标签 0
    processed_label_image = np.zeros_like(label_array, dtype=label_array.dtype)

    for label in unique_labels:
        if label == 0:  # 跳过背景标签
            continue

        # 提取当前器官的二值掩码
        organ_mask = np.zeros_like(label_array, dtype=label_array.dtype)
        organ_mask[label_array == label] = 1
        # organ_mask = organ_mask.transpose(2, 1, 0)
        organ_img = sitk.GetImageFromArray(organ_mask)

        # 2. 处理图像，保留每个器官的最大连通域
        res_mask = max_connected_domain(organ_img)

        processed_label_image[res_mask != 0] = label
        # 3. 保存处理后的图像为新的 .nii.gz 文件

    label_image, affine, header = load_nii_file(label_path)
    processed_label_image = processed_label_image.transpose(2, 1, 0)
    output_path = os.path.join(output_file, label_file)
    save_nii_file(processed_label_image, affine, header, output_path)
    print(f"处理后的标签文件已保存到 {output_path}")


import nibabel as nib
import numpy as np
import os

input_path1 = "./outputs/pelvic_swin_dice1CE0_zhr/predict_CCA2"
input_path2 = "./outputs/pelvic_swin_dice1CE0_zhr/predict_CCA_LR"
input_path3 = "./outputs/pelvic_swin_dice1CE0_zhr/predict"
output_path = "./outputs/pelvic_swin_dice1CE0_zhr/predict_CCA_FINAL"
if not os.path.exists(output_path):
    os.makedirs(output_path)
for inputfile in os.listdir(input_path1):
    # 加载 .nii.gz 格式的标签图像
    label_image1 = nib.load(os.path.join(input_path1, inputfile)).get_fdata()
    label_image2 = nib.load(os.path.join(input_path2, inputfile)).get_fdata()
    label_image3 = nib.load(os.path.join(input_path3, inputfile)).get_fdata()
    # 定义需要从每个标签图像中提取的标签
    labels_from_image1 = [4, 5, 9, 10]  # 从 label_image1 中提取标签 1, 2
    labels_from_image2 = [7, 8, 11, 12, 13, 14, 15, 16, 19, 20]  # 从 label_image2 中提取标签 3, 4
    labels_from_image3 = [1, 2, 3, 6, 17, 18, 21, 22, 23, 24]
    # 创建一个新的标签图像，用于存储合并结果
    merged_label_image = np.zeros_like(label_image1, dtype=np.int32)

    # 将 label_image1 中的指定标签复制到 merged_label_image 中
    for label in labels_from_image1:
        merged_label_image[label_image1 == label] = label

    # 将 label_image2 中的指定标签复制到 merged_label_image 中
    for label in labels_from_image2:
        merged_label_image[label_image2 == label] = label

    # 将 label_image2 中的指定标签复制到 merged_label_image 中
    for label in labels_from_image3:
        merged_label_image[label_image3 == label] = label

    # 将合并后的图像转换为 Nifti1Image 格式，并保存为 .nii.gz 文件
    merged_image_nifti = nib.Nifti1Image(merged_label_image,
                                         affine=nib.load(os.path.join(input_path3, inputfile)).affine)
    nib.save(merged_image_nifti, os.path.join(output_path, inputfile))
