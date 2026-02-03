from dataclasses import dataclass, field
import logging
import typing
from torch.utils.data import Dataset
import json
import numpy as np


from deepspeed import zero
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from peft import LoraConfig, get_peft_model
import transformers
import torch
from transformers import DataCollatorForSeq2Seq, Trainer, AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback

from fastchat.train.train import (
    DataArguments,
    ModelArguments,
    TrainingArguments,
    make_supervised_data_module
)

# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"

@dataclass
class LoraArguments:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: typing.List[str] = field(
        default_factory=lambda: ["q_proj","v_proj","k_proj","o_proj"]
    )
    lora_weight_path: str = ""
    lora_bias: str = "none"
    lora_use_rslora:bool=False

'''
lora_init_lora_weights:
传入 True（默认值）：使用微软参考实现中的默认初始化方法，此时 LoRA 的 B 权重被设置为 0。这意味着在没有进一步训练的情况下，LoRA 适配器将是一个“空操作”（no-op，即不改变模型输出）。
设置为 False：会导致 LoRA 的 A 和 B 权重都进行随机初始化，这意味着在训练之前 LoRA 就不是“空操作”了（会改变模型输出）；此设置仅供调试使用。
传入 'gaussian'：使用高斯分布进行初始化，并根据 LoRA 的秩（rank）对线性层进行缩放。
传入 'loftq'：使用 LoftQ 初始化方法。
传入 'eva'：使用数据驱动的 解释方差适配 (Explained Variance Adaptation, EVA) 初始化。EVA 基于层输入激活值的奇异值分解（SVD）来初始化 LoRA，由于其适应微调数据的能力，能达到 SOTA（目前最佳）性能。
传入 'olora'：使用 OLoRA 初始化。
传入 'pissa'：使用 主奇异值和奇异向量适配 (Principal Singular values and Singular vectors Adaptation, PiSSA) 初始化。它的收敛速度比 LoRA 更快，并最终能获得更优越的性能。此外，与 QLoRA 相比，PiSSA 减少了量化误差，从而带来进一步的提升。
传入 'pissa_niter_[number of iters]'：启动基于快速 SVD（Fast-SVD）的 PiSSA 初始化，其中 [number of iters] 表示执行 FSVD 的子空间迭代次数，必须是非负整数。当迭代次数设为 16 时，可以在几秒钟内完成 7B 模型的初始化，且训练效果与使用标准 SVD 近似相当。
传入 'corda'：使用 面向上下文的分解适配 (Context-Oriented Decomposition Adaptation, CorDA) 初始化。在“指令预览模式”下，它的收敛速度甚至比 PiSSA 更快；在“知识保留模式”下，它能比 LoRA 更好地保留世界知识。
传入 'orthogonal'：将 LoRA 的 A 和 B 初始化为正交矩阵；在这点上它类似于 'olora'，但它不会触碰基座模型的权重（目前仅支持线性层，且要求 r 为偶数）。
'''

def maybe_zero_3(param):
    if hasattr(param, "ds_id"):
        print("zero 3 detected")
        assert param.ds_status == ZeroParamStatus.NOT_AVAILABLE
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param

def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v) for k, v in to_return.items()}
    return to_return


IGNORE_TOKEN_ID = -100

class SupervisedDataset(Dataset):
    def __init__(self,raw_data,tokenizer:transformers.PreTrainedTokenizer,max_len:int=4096):
        super(SupervisedDataset,self).__init__()
        self.tokenizer=tokenizer
        self.max_len=max_len

        self.input_ids=[]
        self.labels=[]
        self.attention_mask=[]
        print("formatting输入数据集")
        for item in raw_data:
            self._process_item(item)
    
    def _process_item(self,example):
        conversations=example["conversations"]
        human_text=None
        gpt_text=None
        for turn in conversations:
            if turn["from"]=="human":
                human_text=turn["value"]
            elif turn["from"]=="gpt" or turn["from"]=="Qwen3-14B":
                gpt_text=turn["value"]
        if not human_text or not gpt_text:
            return

        messages=[
            {"role":"user","content":human_text},
        ]
        prompt_ids=self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False
        )

        response_ids=self.tokenizer(
            gpt_text,
            add_special_tokens=False
        ).input_ids
        input_ids=prompt_ids+response_ids+[self.tokenizer.eos_token_id]
        labels=[IGNORE_TOKEN_ID]*len(prompt_ids)+response_ids+[self.tokenizer.eos_token_id]

        if len(input_ids)>self.max_len:
            input_ids=input_ids[:self.max_len]
            labels=labels[:self.max_len]
        
        self.input_ids.append(input_ids)
        self.labels.append(labels)
        self.attention_mask.append([1]*len(input_ids))

    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self,i):
        return dict(
            input_ids=torch.tensor(self.input_ids[i],dtype=torch.long),
            labels=torch.tensor(self.labels[i],dtype=torch.long),
            attention_mask=torch.tensor(self.attention_mask[i],dtype=torch.long)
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
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, LoraArguments))
    (
        model_args,
        data_args,
        training_args,
        lora_args,
    ) = parser.parse_args_into_dataclasses()

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch.bfloat16
    )
    lora_config = LoraConfig(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        target_modules=lora_args.lora_target_modules,
        lora_dropout=lora_args.lora_dropout,
        bias=lora_args.lora_bias,
        task_type="CAUSAL_LM",
        use_rslora=lora_args.lora_use_rslora,
        init_lora_weights=True
    )
    model=get_peft_model(model, lora_config)
    # model.add_adapter(lora_args)
    # model.print_trainable_parameters()
    if training_args.deepspeed is not None and training_args.local_rank == 0:
        model.print_trainable_parameters()

    if training_args.gradient_checkpointing:
        logging.warning(
            "gradient checkpointing with lora makes requires_grad "
            "incorrect and needs a monkey patch in Trainer or the "
            "wrapped model's forward. ref: "
            "https://github.com/lm-sys/FastChat/pull/138#issuecomment-1509172198"
        )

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
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    # data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    # trainer = Trainer(
    #     model=model, 
    #     tokenizer=tokenizer, 
    #     args=training_args, 
    #     **data_module
    # )

    model.config.use_cache = False


    trainer.train()
    trainer.save_state()

    # Save states. Weights might be a placeholder in zero3 and need a gather
    # state_dict = get_peft_state_maybe_zero_3(
    #     model.named_parameters(), lora_args.lora_bias
    # )
    if training_args.local_rank == 0:
        # model.save_pretrained(training_args.output_dir, state_dict=state_dict)
        model.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train()
