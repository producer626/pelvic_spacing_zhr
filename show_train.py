import os
import random
import SimpleITK as sitk
import shutil
import openpyxl

path = "./test/imagesTs"
save_path = "test_info"
if not os.path.exists(save_path):
    os.makedirs(save_path)
names = os.listdir(path)
a_map = {}
workbook = openpyxl.Workbook()
sheet = workbook.active

# image = sitk.ReadImage("./test/image/s0648_0000.nii.gz")
# image_fdata = sitk.GetArrayFromImage(image)

for name in names:
    s = name[:-16]
    temp = name[:-12]
    if s not in a_map:
        a_map[s] = [name];
    else:
        a_map[s].append(name);
# keys = ['HanSeg_','amos22_','AbdomenCT-1K-Subtask1_','AbdomenCT-1K-Subtask2_','tangdu_','MICCAI2021_']
for key in a_map:
    # if key in keys:
    #     continue
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    a = a_map[key]
    all = []
    all.append(key)
    for j in range(0, 24):
        all.append(0)
    length = int(len(a))
    # random.shuffle(a)
    for i in range(0,length):
        col_num = i + 3
        data = [a[i]]
        # sheet['B1'] = a[i]
        img_src = os.path.join(path,a[i])
        label_src = os.path.join("./test/labelsTs",a[i].replace("_0000.nii.gz",".nii.gz"))
        label = sitk.ReadImage(label_src)
        label_fdata = sitk.GetArrayFromImage(label)
        alist = []

        for j in range(1,25):
            if j in label_fdata:
                # sheet['B' + str(i + 1)] = 1
                data.append(1)
                all[j] = all[j] + 1
                alist.append(j)
            else:
                # sheet['B' + str(i + 1)] = 0
                data.append(0)
        print(a[i],alist)
        for row,value in enumerate(data,start=1):
            sheet.cell(row = row,column = col_num,value = value)
    col_num += 1
    # workbook = openpyxl.Workbook()
    # sheet = workbook.active
    for row, value in enumerate(all, start=1):
        sheet.cell(row=row, column=col_num, value=value)
    workbook.save("./test_info/" + key + ".xlsx")




