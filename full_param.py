from dataclasses import dataclass, field
import logging
import typing
from torch.utils.data import Dataset
import json
import numpy as np

import transformers
import torch
from transformers import DataCollatorForSeq2Seq, Trainer, AutoModelForCausalLM, AutoTokenizer

from fastchat.train.train import (
    DataArguments,
    ModelArguments,
    TrainingArguments,
)

IGNORE_TOKEN_ID = -100

class SupervisedDataset(Dataset):
    def __init__(self, raw_data, tokenizer: transformers.PreTrainedTokenizer, max_len: int = 4096):
        super(SupervisedDataset, self).__init__()
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.input_ids = []
        self.labels = []
        self.attention_mask = []
        print("formatting输入数据集")
        for item in raw_data:
            self._process_item(item)
    
    def _process_item(self, example):
        conversations = example["conversations"]
        human_text = None
        gpt_text = None
        for turn in conversations:
            if turn["from"] == "human":
                human_text = turn["value"]
            elif turn["from"] == "gpt" or turn["from"] == "Qwen3-14B":
                gpt_text = turn["value"]
        if not human_text or not gpt_text:
            return

        messages = [
            {"role": "user", "content": human_text},
        ]
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False
        )

        response_ids = self.tokenizer(
            gpt_text,
            add_special_tokens=False
        ).input_ids
        input_ids = prompt_ids + response_ids + [self.tokenizer.eos_token_id]
        labels = [IGNORE_TOKEN_ID] * len(prompt_ids) + response_ids + [self.tokenizer.eos_token_id]

        if len(input_ids) > self.max_len:
            input_ids = input_ids[:self.max_len]
            labels = labels[:self.max_len]
        
        self.input_ids.append(input_ids)
        self.labels.append(labels)
        self.attention_mask.append([1] * len(input_ids))

    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, i):
        return dict(
            input_ids=torch.tensor(self.input_ids[i], dtype=torch.long),
            labels=torch.tensor(self.labels[i], dtype=torch.long),
            attention_mask=torch.tensor(self.attention_mask[i], dtype=torch.long)
        )

def generate_train_data(data_path, tokenizer, max_seq_length=2048):
    raw_data = json.load(open(data_path, "r"))
    np.random.seed(42) 
    perm = np.random.permutation(len(raw_data))
    split = int(len(perm) * 0.98)
    train_indices = perm[:split]
    eval_indices = perm[split:]
    train_raw_data = [raw_data[i] for i in train_indices]
    eval_raw_data = [raw_data[i] for i in eval_indices]
    print(f"Processing Train Data: {len(train_raw_data)} samples")
    train_dataset = SupervisedDataset(train_raw_data, tokenizer, max_len=max_seq_length)
    print(f"Processing Eval Data: {len(eval_raw_data)} samples")
    eval_dataset = SupervisedDataset(eval_raw_data, tokenizer, max_len=max_seq_length)
    return dict(train_dataset=train_dataset, eval_dataset=eval_dataset)    

def train():
    # 移除 LoraArguments
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    (
        model_args,
        data_args,
        training_args,
    ) = parser.parse_args_into_dataclasses()

    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True
    )

    # --- 关键修改：移除 LoRA Config 和 get_peft_model ---
    # 不需要 LoraConfig
    # 不需要 model = get_peft_model(model, lora_config)

    # 启用梯度检查点（Gradient Checkpointing）对于全量微调至关重要，以节省显存
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=IGNORE_TOKEN_ID 
    )
    
    data_module = generate_train_data(tokenizer=tokenizer, data_path=data_args.data_path)
    
    trainer = Trainer(
        model=model, 
        tokenizer=tokenizer, 
        args=training_args, 
        train_dataset=data_module["train_dataset"],
        eval_dataset=data_module["eval_dataset"],
        data_collator=data_collator
    )

    # 全量微调时，通常不需要强制 use_cache=False，但在开启 gradient_checkpointing 时必须为 False
    if training_args.gradient_checkpointing:
        model.config.use_cache = False


    trainer.train()
        
    trainer.save_state()

    trainer.save_model(training_args.output_dir)

if __name__ == "__main__":
    train()