import json
import matplotlib.pyplot as plt

train_path="/home/test/workspace/datasets/ForPredict/train_data_cn_processed_50_v2_1.json"
eval_path="/home/test/workspace/datasets/ForPredict/train_data_cn_processed_50.json"
with open(train_path,'r') as f:
    data=json.load(f)

max_v:int=0
min_v:int=100
value_dict={}
for item in data:
    value_now=int(item["conversations"][1]["value"])
    max_v=max(max_v,value_now)
    min_v=min(min_v,value_now)
print(max_v,min_v)

value_dict={}
for i in range(0,max_v+1,50):
    if i not in value_dict:
        value_dict[i]=0
for item in data:
    value_now=int(item["conversations"][1]["value"])
    value_dict[value_now]+=1

value_dict = {k: v for k, v in value_dict.items() if v != 0}
for k, v in value_dict.items():
    print(f"{k}:{v}")


keys = list(value_dict.keys())
values = list(value_dict.values())
plt.figure(figsize=(120, 10)) #
bars = plt.bar(keys, values)
colors = plt.cm.viridis(range(len(keys)))
for bar, color in zip(bars, colors):
    bar.set_color(color)
plt.xticks(keys,rotation=60,fontsize=8)
for bar, value in zip(bars, values):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.5,
             str(value), ha='center', va='bottom', fontsize=6)
plt.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig("train_data_cn_processed_50_v2_1.svg")