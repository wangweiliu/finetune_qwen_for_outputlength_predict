import json

def filter_json_data(file_path, output_path):
    # 1. 读取JSON文件
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 定义删除的目标数量
    # 注意：根据你提供的示例，value是字符串格式
    targets = {
        "0": 3,
        "250":100
    }
    
    # 用于记录已经删除了多少条
    deleted_counts = {"0": 0, "250": 0}
    
    new_data = []

    # 2. 遍历并过滤
    for item in data:
        try:
            # 获取第二个对话中的预测token数值 (value)
            current_value = item['conversations'][1]['value']
        except (IndexError, KeyError):
            current_value = None

        # 检查是否命中了删除条件
        if current_value in targets and deleted_counts[current_value] < targets[current_value]:
            # 如果在删除名单内且删除数量还未达标，则跳过此条（即删除）
            deleted_counts[current_value] += 1
            continue
        else:
            # 否则保留该记录
            new_data.append(item)

    # 打印处理结果
    print(f"处理完成：")
    for val, count in deleted_counts.items():
        print(f" - 已删除 value=={val} 的记录: {count} 条")
    print(f"剩余总记录数: {len(new_data)}")

    # 3. 保存新文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_data, f, ensure_ascii=False, indent=2)

# 使用示例
filter_json_data('/home/test/workspace/datasets/ForPredict/train_data_cn_processed_50_v2_1.json', '/home/test/workspace/datasets/ForPredict/train_data_cn_processed_50_v2_2.json')