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
input_file = './outputs/pelvic_swin_dice1CE0_zhr/predict_CCA_FINAL'
output_file = './outputs/pelvic_swin_dice1CE0_zhr/predict_CCA_FINAL2'
if not os.path.exists(output_file):
    os.makedirs(output_file)
unprocessed_organs = [1,2,3,17,21,22,23,24]
delete_organs = [86, 88, 89, 90, 91, 93, 94]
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
        elif label in unprocessed_organs:
            processed_label_image[label_array == label] = label
        elif label not in delete_organs:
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
