import json
import math
import os
from tqdm import tqdm

# ================= 配置区域 =================

INPUT_FILE = "/home/test/workspace/datasets/ForPredict/raw_cn_data/unique_wiki_data_final_20260129_131518.json"
OUTPUT_FILE = "/home/test/workspace/datasets/ForPredict/unique_wiki_data_final_20260129_131518_processed_50.json"

QUERY_PROMPT = "Don't output the response for the above instruction. Instead, you need to predict the number of tokens in your response. Output one number only."


ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n"
    "{instruction}\n\n"
    "### Response:\n"
    "{query_prompt}"
)


round_step=50

def process_data():
    print(f"正在读取文件: {INPUT_FILE}")
    if not os.path.exists(INPUT_FILE):
        print("错误：找不到输入文件！")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    new_data = []
    
    print("开始格式化数据 (仅修改 Prompt，保留原始数值)...")
    
    for item in tqdm(raw_data):
        new_item = item.copy()
        conversations = item.get("conversations", [])
        
        human_turn = None
        gpt_turn = None
        
        for turn in conversations:
            if turn['from'] == 'human':
                human_turn = turn
            elif turn['from'] in ['gpt', 'Qwen3-14B', 'model', 'assistant']:
                gpt_turn = turn
        
        if human_turn and gpt_turn:
            original_instruction = human_turn['value']
            # 直接获取原始的 "599" 等数值，不做任何修改
            original_value = gpt_turn['value'] 

            # --- 核心逻辑: 套用模板 ---
            formatted_input = ALPACA_TEMPLATE.format(
                instruction=original_instruction,
                query_prompt=QUERY_PROMPT
            )
            
            # 更新 Human 输入
            human_turn['value'] = formatted_input
            
            val_int = int(float(original_value)) # 先转float防错，再转int
            # 执行向上取整逻辑: ceil(599 / 50) * 50 = ceil(11.98) * 50 = 12 * 50 = 600
            if val_int == 0:
                rounded_val = 0
            else:
                rounded_val = math.ceil(val_int / round_step) * round_step
            # 转回字符串
            gpt_turn['value'] = str(rounded_val)
            
            # 重组
            new_item['conversations'] = [human_turn, gpt_turn]
            new_data.append(new_item)

    # 保存
    print(f"处理完成，写入文件: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(new_data, f, ensure_ascii=False, indent=4)
        
    # 打印前 1 条示例供检查
    if len(new_data) > 0:
        print("\n=== 转换后的数据示例 ===")
        print(json.dumps(new_data[0], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    process_data()