import nibabel as nib
import numpy as np
import scipy.ndimage as ndimage
import os


def process_label_image(label_image):
    """
    处理标签文件，使每个器官只保留最大的连通域，其余部分置为背景。

    参数：
        label_image (numpy array): 器官标签文件，3D 图像。

    返回：
        numpy array: 处理后的标签文件。
    """
    # 获取标签中所有的唯一器官标签（假设背景标签是 0）
    unique_labels = np.unique(label_image)
    print(unique_labels)
    # 创建与 label_image 大小相同的空白数组，初始化为背景标签 0
    processed_label_image = np.zeros_like(label_image, dtype=label_image.dtype)

    for label in unique_labels:
        if label == 0:  # 跳过背景标签
            continue

        # 提取当前器官的二值掩码
        organ_mask = (label_image == label)

        # 对二值掩码进行连通域分析
        labeled_array, num_features = ndimage.label(organ_mask)

        if num_features == 0:
            continue  # 没有连通区域，跳过

        # 计算每个连通域的大小
        sizes = ndimage.sum(organ_mask, labeled_array, range(1, num_features + 1))
        # sizes = ndimage.sum(organ_mask)
        # 找到最大的连通域
        largest_component = np.argmax(sizes) + 1  # 注意连通域的索引是从 1 开始

        # 将最大的连通域赋给新的标签图像
        processed_label_image[labeled_array == largest_component] = label


    return processed_label_image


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


# 示例：处理 .nii.gz 文件
input_file = './outputs/pelvic_swin_dice1CE1_zhr/predict'
output_file = './outputs/pelvic_swin_dice1CE1_zhr/predict_CCA'

for label_file in os.listdir(input_file):
    label_path = os.path.join(input_file, label_file)
    # 1. 读取 .nii.gz 文件
    label_image, affine, header = load_nii_file(label_path)
    print(label_image.shape)

    # 2. 处理图像，保留每个器官的最大连通域
    processed_label_image = process_label_image(label_image)

    # 3. 保存处理后的图像为新的 .nii.gz 文件
    output_path = os.path.join(output_file, label_file)
    print(processed_label_image.shape)
    save_nii_file(processed_label_image, affine, header, output_path)

    print(f"处理后的标签文件已保存到 {output_path}")

