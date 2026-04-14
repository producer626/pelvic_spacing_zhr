import json
import random

# 读取 JSON 文件
input_file = "./dataset/dataset_pelvic_1202temp.json"  # 替换为你的 JSON 文件路径
output_file = "./dataset/dataset_pelvic_1202temp.json"  # 输出文件路径

# 读取文件内容
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)
a=len(data["training"])+len(data["validation"])
print(a)
# # 检查 "training" 数据是否存在
# if "training" in data:
#     training_data = data["training"]
#
#     # 确保数据量大于 150 才能随机删除
#     if len(training_data) > 150:
#         # 随机删除，直到只剩下 150 个
#         while len(training_data) > 150:
#             training_data.pop(random.randint(0, len(training_data) - 1))
#
#         # 打印剩余的数据量
#         print(f"删除后剩余训练数据: {len(training_data)}")
#     else:
#         print("训练数据不足 150 条，无需删除。")
# else:
#     print("未找到 'training' 数据字段。")
#
# # 将结果写回到 JSON 文件
# with open(output_file, "w", encoding="utf-8") as f:
#     json.dump(data, f, indent=4, ensure_ascii=False)
#
# print(f"处理后的数据已保存到 {output_file}")
