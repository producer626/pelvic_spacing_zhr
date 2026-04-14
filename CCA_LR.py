import os

import SimpleITK as sitk
import numpy as np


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


# input_path = "./outputs/pelvic_swin_dice1CE0_zhr/predict"
# output_path = "./outputs/pelvic_swin_dice1CE0_zhr/predict_CCA_fumerLR
input_path = "./outputs/pelvic_swin_dice1CE1_zhr/predict_terminal3"
output_path = "./outputs/pelvic_swin_dice1CE0_zhr/predict_terminal3_LR"
if not os.path.exists(output_path):
    os.makedirs(output_path)
# 左右器官标签对（根据实际数据修改）
organ_pairs = [
    (7, 8),  # 左股骨和右股骨
    (11, 12),
    (13, 14),
    (15, 16),
    (19, 20),
]
other_organ_pairs = [
    (11, 12),
    (13, 14),
    (15, 16),
    (19, 20),
    # (21, 22),
    # (23, 24),
    # 可以继续添加更多器官对
]
for imgfile in os.listdir(input_path):
    input_image_path = os.path.join(input_path, imgfile)
    output_image_path = os.path.join(output_path, imgfile)
    # 执行主函数
    # 1. 加载图像
    print(f"Loading image from {input_image_path}...")
    prediction_sitk = sitk.ReadImage(input_image_path)

    # 2. 进行后处理
    print("Processing the organ pairs...")
    postprocessed_image= postprocess_multiple_organ_pairs(prediction_sitk, organ_pairs, 0.5)

    # 3. 保存处理后的图像
    print(f"Saving processed image to {output_path}...")
    sitk.WriteImage(postprocessed_image, output_image_path)
    print("Processing completed.")
