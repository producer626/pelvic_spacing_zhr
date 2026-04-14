# lets test it
from dcmrtstruct2nii import dcmrtstruct2nii, list_rt_structs

print(list_rt_structs('/media/user_gou/1c618aae-7fec-430d-8c2e-05c8b44404ed/pelvic_spacing_cpuset/outputs/terminal3_dcm2dcm/1.2.156.112605.189250948013377.250707030202.3.9212.152659_rtstruct.dcm'))

dcmrtstruct2nii(rtstruct_file='/media/user_gou/1c618aae-7fec-430d-8c2e-05c8b44404ed/pelvic_spacing_cpuset/outputs/terminal3_dcm2dcm/1.2.156.112605.189250948013377.250707030202.3.9212.152659_rtstruct.dcm',
				dicom_file='/media/user_gou/ElementsZHR/XJ_2ed_data_20250715/XJ_xiaohuadao_DCMdata_20250715/Dingxiaosheng/20250707/1.2.156.112605.189250948013377.250707030202.3.9212.152659',
 				output_path='/media/user_gou/1c618aae-7fec-430d-8c2e-05c8b44404ed/pelvic_spacing_cpuset/outputs/')
