import json
import math
import random
import time
import pandas as pd
import numpy as np
from openai import OpenAI
from tqdm import tqdm

DATA_PATH = "/home/test/workspace/datasets/ForPredict/eval/qwen_500.json"
BASE_URL = "http://localhost:12345/v1"
MODEL_NAME = "qwen-length-predictor"
NUM_SAMPLES = 500  # 每轮评估的样本数
NUM_RUNS = 3       # 总共跑几遍


QUERY_PROMPT = "\nDon't output the response for the above instruction. Instead, you need to predict the number of tokens in your response. Output one number only."
ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n"
    "{instruction}\n\n"
    "### Response:\n"
    "{query_prompt}"
)

client = OpenAI(api_key="EMPTY", base_url=BASE_URL)


def load_data(path, num):
    data_list = []
    with open(path, 'r', encoding='utf-8') as f:
        full_data = json.load(f)
    
    # 随机采样
    sampled_items = random.sample(full_data, min(num, len(full_data)))
    
    for item in sampled_items:
        conversations = item.get("conversations", [])
        input_text = ""
        output_text = ""
        for msg in conversations:
            role = msg.get("from", "")
            value = msg.get("value", "")
            if role == "human":
                input_text = value
            elif role != "human" and role != "system": 
                output_text = value
        
        data_list.append({
            "input": input_text,
            "true_val": output_text
        })
    return data_list

def predict_and_eval(data_list):
    predicted_lengths = []
    true_lengths = []
    
    for item in tqdm(data_list, desc="Inference"):
        # 1. 构造 Prompt
        formatted_content = ALPACA_TEMPLATE.format(
            instruction=item["input"],
            query_prompt=QUERY_PROMPT
        )
        
        # 2. 调用 API (采用贪婪解码)
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": formatted_content}],
                temperature=0,  # 贪婪模式
                top_p=1,
                max_tokens=20,
                extra_body={"top_k": 1, "chat_template_kwargs": {"enable_thinking": False}}
            )
            pred_str = completion.choices[0].message.content.strip()
            # 简单清理：只取第一行数字
            pred_val = int(pred_str.split('\n')[0].replace(',', ''))
        except Exception as e:
            print("error!!!")
            pred_val = 0 # 报错则记为0
            
        true_val = math.ceil(float(item["true_val"]) / 50) * 50
        
        predicted_lengths.append(pred_val)
        true_lengths.append(true_val)

    # d_max = abs(predict - gt)
    d_max = [abs(p - t) for p, t in zip(predicted_lengths, true_lengths)]
    
    mae = sum(d_max) / len(d_max)
    acc_50t = sum([1 if x <= 50 else 0 for x in d_max]) / len(d_max) * 100
    acc_100t = sum([1 if x <= 100 else 0 for x in d_max]) / len(d_max) * 100
    
    return mae, acc_50t, acc_100t


if __name__ == "__main__":
    runs_mae = []
    runs_acc50 = []
    runs_acc100 = []

    print(f"开始执行评估：模型={MODEL_NAME}, 样本数={NUM_SAMPLES}, 运行轮数={NUM_RUNS}")

    for r in range(NUM_RUNS):
        print(f"\n>>> 第 {r+1} 轮测试中...")
        
        current_data = load_data(DATA_PATH, NUM_SAMPLES)
        
        mae, acc50, acc100 = predict_and_eval(current_data)
        
        runs_mae.append(mae)
        runs_acc50.append(acc50)
        runs_acc100.append(acc100)
        
        print(f"本轮结果：MAE={mae:.2f}, Acc@50={acc50:.2f}%, Acc@100={acc100:.2f}%")

    final_mae = np.mean(runs_mae)
    final_acc50 = np.mean(runs_acc50)
    final_acc100 = np.mean(runs_acc100)

    print("\n" + "="*60)
    print(f"最终平均指标 ({NUM_RUNS} 轮平均值):")
    print(f"Mean MAE:    {final_mae:.2f}")
    print(f"Mean Acc@50:  {final_acc50:.2f}%")
    print(f"Mean Acc@100: {final_acc100:.2f}%")
    print("="*60)


















# import json
# import math
# import random
# import pandas as pd

# def load_conversation_data(path, num=100):
#     data = []
#     with open(path, 'r', encoding='utf-8') as f:
#         full_data = json.load(f)
#     total_lines = len(full_data)
#     sample_num = min(num, total_lines)
#     sampled_items = random.sample(full_data, sample_num)
#     for item in sampled_items:
#         conversations = item.get("conversations", [])
#         input_text = ""
#         output_text = ""
#         for msg in conversations:
#             role = msg.get("from", "")
#             value = msg.get("value", "")
            
#             if role == "human":
#                 input_text = value
#             elif role != "human" and role != "system": 
#                 output_text = value
        
#         data.append({
#             "id": item.get("id"),
#             "input": input_text,
#             "output": output_text
#         })
#     return pd.DataFrame(data)

# num=100
# df = load_conversation_data("/home/test/workspace/datasets/ForPredict/eval/normal_output_100.json", num)
# data = df["input"]
# length = df["output"].astype(float).astype(int)
# length = df["output"].apply(lambda x: math.ceil(float(x) / 50) * 50)
# print(f"Sample Input: {data.iloc[0]}")
# print(f"Sample Length/Output: {length.iloc[0]}")
# predicted_length=[]

# data=df["input"]
# length = df["output"].apply(lambda x: math.ceil(float(x) / 50) * 50)
# predicted_length=[]
# print(f"Data[1]: {data[1]}, Length[1]: {length[1]}")


# from openai import OpenAI
# import time

# client = OpenAI(
#     api_key="EMPTY",
#     base_url="http://localhost:12345/v1",
# )
# QUERY_PROMPT = "\nDon't output the response for the above instruction. Instead, you need to predict the number of tokens in your response. Output one number only."
# ALPACA_TEMPLATE = (
#     "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
#     "### Instruction:\n"
#     "{instruction}\n\n"
#     "### Response:\n"
#     "{query_prompt}"
# )
# for item in data:
#     formatted_content = ALPACA_TEMPLATE.format(
#         instruction=item,
#         query_prompt=QUERY_PROMPT
#     )
#     #print(item)
#     start_time = time.time()
#     completion = client.chat.completions.create(
#         model="qwen-length-predictor",
#         messages=[
#             {"role": "user", "content": formatted_content}
#         ],
#         temperature=0,
#         top_p=1,
#         max_tokens=512,
#         extra_body={
#             "top_k": 1, 
#             "chat_template_kwargs": {"enable_thinking": False}
#         },
#     )
#     end_time = time.time()
#     predicted_length.append(int(completion.choices[0].message.content.strip()))
#     print(f"Time taken: {end_time - start_time}s")
#     #print(completion.choices[0].message.content)


# d_max = [abs(x - y) for x, y in zip(predicted_length, length)]

# diff = sum(d_max)
# acc_50t = sum([1 if x <= 50 else 0 for x in d_max])
# acc_100t = sum([1 if x <= 100 else 0 for x in d_max])

# print("\n" + "="*50)
# print(f"{'Index':<8} | {'Predict':<10} | {'True':<10} | {'Diff':<10}")
# print("-" * 50)
# for i in range(len(predicted_length)):
#     print(f"{i:<8} | {predicted_length[i]:<10} | {length[i]:<10} | {d_max[i]:<10}")

# total_num = len(predicted_length)
# print("="*50)
# print(f"测试样本总数: {total_num}")
# print(f"平均绝对误差 (MAE): {diff / total_num:.2f}")
# print(f"50-token 准确率 (Error <= 50):  {acc_50t / total_num * 100:.2f}%")
# print(f"100-token 准确率 (Error <= 100): {acc_100t / total_num * 100:.2f}%")
# print("="*50)