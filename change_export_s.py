import os
import SimpleITK as sitk
path = os.path.join("./test/labelsTs")
savepath = os.path.join("./test/labelsTs_save")
if not os.path.exists(savepath):
    os.makedirs(savepath)
names = os.listdir(path)
for name in names:
    label_path = os.path.join(path,name)
    label = sitk.ReadImage(label_path)
    label_data = sitk.GetArrayFromImage(label)
    label_data[label_data == 21] = 17
    label_data[label_data == 24] = 18
    label_data[label_data == 22] = 0
    label_data[label_data == 23] = 0
    savelabel = sitk.GetImageFromArray(label_data)
    savelabel.SetSpacing(label.GetSpacing())
    savelabel.SetDirection(label.GetDirection())
    savelabel.SetOrigin(label.GetOrigin())
    sitk.WriteImage(savelabel,os.path.join(savepath,name))