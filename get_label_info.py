import json
import random
import os
import SimpleITK as sitk
import  nibabel as nib
import numpy as np
from collections import defaultdict

# 加载原始 JSON 文件
with open('./dataset/dataset_pelvic.json', 'r') as file:
    data = json.load(file)

train = data["training"]
label_counts = defaultdict(int)
print(len(train))
print(len(data["validation"]))
# for trainsample in train:
#     tl_path = trainsample["label"].replace("..",'.')
#     label = sitk.ReadImage(tl_path)
#     label_data = sitk.GetArrayFromImage(label)
#     labelsum = np.unique(label_data)
#     for label in labelsum:
#         label_counts[int(label)] += 1
#
# for label, count in sorted(label_counts.items()):
#     print(count)

# minCT = 0.0
# maxCT = 0.0
# mincount = 0
# maxcount = 0
# for trainsample in train:
#     ti_path = trainsample["image"].replace("..",'.')
#     img = nib.load(ti_path)
#     tl_path = trainsample["label"].replace("..",'.')
#     label = nib.load(tl_path)
#     img_data = img.get_fdata()
#     label_data = label.get_fdata()
#     label_organ_data = label_data > 0
#     # print(label_organ_data)
#     # print(f"min: {np.min(label_organ_data)}")
#     # print(f"max: {np.max(label_organ_data)}")
#
#     # min: -1289.0
#     # max: 4250.0
#     img_organ_data = img_data * label_organ_data
#     # print(np.max(img_organ_data))
#     if np.min(img_organ_data) < minCT:
#         minCT = np.min(img_organ_data)
#     if np.max(img_organ_data) > maxCT:
#         maxCT = np.max(img_organ_data)

    # min: -3766.0
    # max: 7210.0
    # if np.min(img_data) < minCT:
    #     minCT = np.min(img_data)
    # if np.max(img_data) > maxCT:
    #     maxCT = np.max(img_data)
    # print(f"min: {minCT}")
    # print(f"max: {maxCT}")

#     if np.min(img_organ_data) >= -1023:
#         mincount += 1n(img_organ_data) >= -1023:
#         mincount += 1
#     if np.max(img_organ_data) <= 1060:
#         maxcount += 1
#     print(f"mincount: {mincount}")
#     print(maxcount)
# print(len(train))
#     if np.max(img_organ_data) <= 1060:
#         maxcount += 1
#     print(f"mincount: {mincount}")
#     print(maxcount)
# print(len(train))