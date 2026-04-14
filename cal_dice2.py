import nibabel as nib
import os
import argparse
import numpy as np
import openpyxl
import json
from utils.utils import dice, resample_3d


def read_json_file(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
        return data


def main():
    # args = parser.parse_args()
    # args.test_mode = True
    data_dir = './dataset/dataset_pelvic.json'
    # 加载 organ 名称的 JSON 文件
    json_file = read_json_file(data_dir)
    organ_dict_en = json_file["labels"]
    organ_dict_ch = json_file["labels_ch"]

    # 创建新的 Excel 工作簿以保存结果
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    # 填充 Excel 表格中的 organ 名称
    ...

    # 定义 .nii.gz 文件的路径
    output_directory = "./outputs/" + "pelvic_swin_dice1CE0_zhr"
    predict_path = os.path.join(output_directory, "predict_CCA_FINAL2")

    if not os.path.exists(predict_path):
        os.makedirs(predict_path)

    # 假设你有标签和预测输出的 .nii.gz 文件路径
    label_dir = "./data/test/labelsTs"
    # output_dir = os.path.join(args.pretrained_dir, "outputs")  # 根据需要调整路径
    count = [0 for i in range(0, 24)]
    dice_all = [0 for i in range(0, 24)]
    dice_avg = [0 for i in range(0, 24)]
    # 遍历标签目录中的图像
    for img_name in os.listdir(label_dir):
        if img_name.endswith('.nii.gz'):
            label_path = os.path.join(label_dir, img_name)
            output_path = os.path.join(predict_path, img_name.replace('.nii.gz', '_0000.nii.gz'))  # 修改为你的预测文件路径

            # 加载标签和预测输出
            val_labels = nib.load(label_path).get_fdata()
            val_outputs = nib.load(output_path).get_fdata()

            # 如果需要，将 val_outputs 转换为 uint8 类型
            val_outputs = np.argmax(val_outputs, axis=0).astype(np.uint8)  # 根据你的输出格式调整

            # 继续之前的处理逻辑
            original_affine = nib.load(label_path).affine
            target_shape = val_labels.shape
            data = [img_name[:-7]]

            # 计算 Dice 分数
            dice_list_sub = []
            for i in range(1, 25):
                organ_Dice = dice(val_outputs == i, val_labels == i)
                print(organ_Dice)
                if (val_labels == i).sum() == 0:
                    data.append("NAN")
                else:
                    dice_all[i - 1] += organ_Dice
                    count[i - 1] += 1
                    dice_list_sub.append(organ_Dice)
                    data.append(organ_Dice)

            mean_dice_new = np.mean(dice_list_sub)
            data.append(mean_dice_new)
            print(img_name + " Mean Organ Dice: {}".format(mean_dice_new))

            # 保存输出
            # nib.save(nib.Nifti1Image(val_outputs, original_affine), os.path.join(predict_path, img_name))

            # 将结果写入 Excel
            for row, value in enumerate(data, start=1):
                sheet.cell(row=row, column=3, value=value)

    # 计算并写入平均 Dice 分数
    for i in range(0, 24):
        dice_avg[i] = dice_all[i] / count[i] if count[i] > 0 else 0
    dice_avg.append(np.mean(dice_avg))

    for row, value in enumerate(dice_avg, start=2):
        sheet.cell(row=row, column=4, value=value)

    workbook.save(os.path.join(output_directory, "predict_CCA_FINAL2.xlsx"))
    print(dice_avg)
    print("Overall Mean Dice: {}".format(np.mean(dice_avg)))


if __name__ == "__main__":
    main()
