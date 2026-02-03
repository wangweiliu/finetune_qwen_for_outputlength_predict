import json
import re

def filter_chinese_data(input_file, output_file):
    # 匹配中文字符的正则表达式
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]')

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    filtered_data = []

    for item in data:
        # 找到 human 发送的那条对话
        human_conv = next((conv for conv in item["conversations"] if conv["from"] == "human"), None)
        
        if human_conv:
            # 检查 value 中是否包含中文字符
            if chinese_pattern.search(human_conv["value"]):
                filtered_data.append(item)

    # 将结果写入新文件，不影响原文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, ensure_ascii=False, indent=2)

    print(f"筛选完成！总计保留了 {len(filtered_data)} 条数据。")
    print(f"结果已保存至: {output_file}")

# 使用方法
input_json = "/home/test/workspace/datasets/ForPredict/merged_shuffled_train_newest_1_23.json"  # 你的原始文件名
output_json = "train_data_cn.json" # 筛选后的文件名
filter_chinese_data(input_json, output_json)