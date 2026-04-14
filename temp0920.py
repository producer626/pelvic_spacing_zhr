import nibabel as nib
import numpy as np
import scipy.ndimage as ndimage
import os

a = np.array([[0, 0, 1, 1, 0, 0],
              [0, 2, 2, 1, 3, 3],
              [1, 1, 0, 4, 1, 0],
              [0, 0, 2, 1, 0, 3]])
unique_labels = np.unique(a)
# 创建与 label_image 大小相同的空白数组，初始化为背景标签 0
processed_label_image = np.zeros_like(a)

for label in unique_labels:
    if label == 0:  # 跳过背景标签
        continue
    organ_mask = (a == label)
    labeled_array, num_features = ndimage.label(organ_mask)
    print(labeled_array)
    print(num_features)

    sizes = ndimage.sum(organ_mask, labeled_array, range(1, num_features + 1))
    # sizes = ndimage.sum(a)
    print(sizes)
    largest_component = np.argmax(sizes) + 1
    print(largest_component)
    processed_label_image[labeled_array == largest_component] = label
print(processed_label_image)