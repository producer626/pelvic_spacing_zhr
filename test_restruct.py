import os
import numpy as np
import SimpleITK as sitk
from rt_utils import RTStructBuilder

dicom_dir = "/media/user_gou/ElementsZHR/XJ_2ed_data_20250715/XJ_xiaohuadao_DCMdata_20250715/Dingxiaosheng/20250707/1.2.156.112605.189250948013377.250707030202.3.9212.152659"
rtstruct_path = "/media/user_gou/1c618aae-7fec-430d-8c2e-05c8b44404ed/pelvic_spacing_cpuset/outputs/terminal3_dcm2dcm_2/1.2.156.112605.189250948013377.250707030202.3.9212.152659_rtstruct.dcm"

# 读取 DICOM 尺寸 (X,Y,Z)
reader = sitk.ImageSeriesReader()
series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(dicom_dir)
files = max([sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_dir, sid) for sid in series_ids],
            key=lambda f: len(f))
reader.SetFileNames(files)
img = reader.Execute()
size_xyz = img.GetSize()

# 读取 RTSTRUCT
rt = RTStructBuilder.create_from(dicom_series_path=dicom_dir, rt_struct_path=rtstruct_path)

# 兼容获取 ROI 名称
try:
    roi_names = rt.get_roi_names()
except AttributeError:
    ds = rt.ds
    roi_names = [str(it.ROIName) for it in getattr(ds, "StructureSetROISequence", []) if hasattr(it, "ROIName")]

print("ROI count:", len(roi_names), roi_names)

# 校验每个 ROI 掩膜尺寸与非空
for name in roi_names:
    mask = rt.get_roi_mask_by_name(name)  # 常见返回 (Y, X, Z)
    print(name, "mask (Y,X,Z) =", mask.shape, "voxels =", int(mask.sum()))
    assert mask.shape == (size_xyz[1], size_xyz[0], size_xyz[2])