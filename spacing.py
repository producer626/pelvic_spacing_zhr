import os
import SimpleITK as sitk
import numpy as np
train_img = "./data/imagesTr"
train_label = "./data/labelsTr"
test_img = "./data/test/imagesTs"
test_label = "./data/test/labelsTs"
save_path = "./data_spacing"

def resize_image_by_spacing(itkimage, newSpacing, resamplemethod=sitk.sitkNearestNeighbor):
    resampler = sitk.ResampleImageFilter()
    originSize = itkimage.GetSize()  # 原来的体素块尺寸
    originSpacing = itkimage.GetSpacing()
    newSpacing = np.array(newSpacing, float)
    factor = originSpacing / newSpacing
    newSize = originSize * factor
    newSize = newSize.astype(np.int32)  # spacing肯定不能是整数
    resampler.SetReferenceImage(itkimage)  # 需要重新采样的目标图像
    resampler.SetSize(newSize.tolist())
    resampler.SetOutputSpacing(newSpacing.tolist())
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(resamplemethod)
    itkimgResampled = resampler.Execute(itkimage)  # 得到重新采样后的图像
    return itkimgResampled


names = os.listdir(train_img)
save_img_path = os.path.join(save_path, "imagesTr")
save_label_path = os.path.join(save_path, "labelsTr")
if not os.path.exists(save_img_path):
    os.makedirs(save_img_path)
if not os.path.exists(save_label_path):
    os.makedirs(save_label_path)
for name in names:
    print(name)
    try:
        img = sitk.ReadImage(os.path.join(train_img,name))
        label = sitk.ReadImage(os.path.join(train_label,name.replace("_0000.nii.gz",".nii.gz")))
    except:
        continue
    save_img = resize_image_by_spacing(img, (2.07,2.07,2.07), resamplemethod=sitk.sitkLinear)
    save_label = resize_image_by_spacing(label, (2.07,2.07,2.07), resamplemethod=sitk.sitkNearestNeighbor)
    sitk.WriteImage(save_img,os.path.join(save_img_path,name))
    sitk.WriteImage(save_label,os.path.join(save_label_path,name.replace("_0000.nii.gz",".nii.gz")))


names_1 = os.listdir(test_img)
save_img_path = os.path.join(save_path, os.path.join("test", "imagesTr"))
save_label_path = os.path.join(save_path, os.path.join("test", "labelsTr"))
if not os.path.exists(save_img_path):
    os.makedirs(save_img_path)
if not os.path.exists(save_label_path):
    os.makedirs(save_label_path)
for name in names_1:
    print(name)
    try:
        img = sitk.ReadImage(os.path.join(test_img,name))
        label = sitk.ReadImage(os.path.join(test_label,name.replace("_0000.nii.gz",".nii.gz")))
    except:
        continue
    save_img = resize_image_by_spacing(img, (2.07,2.07,2.07), resamplemethod=sitk.sitkLinear)
    save_label = resize_image_by_spacing(label, (2.07,2.07,2.07), resamplemethod=sitk.sitkNearestNeighbor)
    sitk.WriteImage(save_img,os.path.join(save_img_path,name))
    sitk.WriteImage(save_label,os.path.join(save_label_path,name.replace("_0000.nii.gz",".nii.gz")))