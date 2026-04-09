import os
import re
import argparse
import torch
import numpy as np
from datasets import load_dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, GPT2ForSequenceClassification, Trainer, TrainingArguments, \
    DataCollatorWithPadding
import evaluate

from gpt_lora import apply_gpt2_lora

# Assume apply_gpt2_lora is imported from Script 2

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=["mnli", "wikisql"], required=True)
parser.add_argument("--config_name", type=str, required=True)
parser.add_argument("--rank", type=int, required=True)
parser.add_argument("--alpha", type=int, required=True)
parser.add_argument("--targets", nargs="+", required=True, choices=["q", "k", "v", "o"])
args = parser.parse_args()

tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")
tokenizer.pad_token = tokenizer.eos_token

if args.task == "mnli":
    dataset = load_dataset("glue", "mnli")


    def prep_mnli(e):
        return tokenizer(e["premise"], e["hypothesis"], truncation=True, max_length=128)


    tokenized_ds = dataset.map(prep_mnli, batched=True)

    model = GPT2ForSequenceClassification.from_pretrained("gpt2-medium", num_labels=3)
    model.config.pad_token_id = tokenizer.pad_token_id
    eval_name = "validation_matched"

elif args.task == "wikisql":
    dataset = load_dataset("wikisql", trust_remote_code=True)  # Requires datasets==2.19.2


    def prep_sql(e):
        ins, labs = [], []
        for q, sql in zip(e["question"], e["sql"]):
            p_ids = tokenizer.encode(f"Question: {q}\nSQL: ", add_special_tokens=False)
            t_ids = tokenizer.encode(f"{sql['human_readable']}{tokenizer.eos_token}", add_special_tokens=False)
            ins.append((p_ids + t_ids)[:128] + [tokenizer.pad_token_id] * max(0, 128 - len(p_ids + t_ids)))
            labs.append(([-100] * len(p_ids) + t_ids)[:128] + [-100] * max(0, 128 - len(p_ids + t_ids)))
        return {"input_ids": ins, "labels": labs}


    tokenized_ds = dataset.map(prep_sql, batched=True)

    model = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    eval_name = "validation"

# Inject Custom LoRA
for param in model.parameters(): param.requires_grad = False
model = apply_gpt2_lora(model, args.rank, args.alpha, args.targets)
for n, p in model.named_parameters():
    if "lora_" in n or "score" in n: p.requires_grad = True

# Training
trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir=f"./results", per_device_train_batch_size=8, num_train_epochs=10),
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds[eval_name],
    data_collator=DataCollatorWithPadding(tokenizer)
)
trainer.train()

# Task-Specific Evaluation
if args.task == "mnli":
    metric = evaluate.load("accuracy")
    preds = np.argmax(trainer.predict(tokenized_ds[eval_name]).predictions, axis=-1)
    score = metric.compute(predictions=preds, references=tokenized_ds[eval_name]["label"])["accuracy"]

elif args.task == "wikisql":
    def normalize_sql(s):
        s = re.sub(r'\s+', ' ', s.lower().strip())
        s = re.sub(r'\s*([=<>])\s*', r'\1', s)
        if " where " in s:
            parts = s.split(" where ")
            return f"{parts[0]} where {' and '.join(sorted([c.strip() for c in parts[1].split(' and ')]))}"
        return s


    exact_matches, total = 0, 1000
    model.eval()
    for i in range(total):
        q, ref = dataset["validation"][i]["question"], dataset["validation"][i]["sql"]["human_readable"]
        inputs = tokenizer(f"Question: {q}\nSQL: ", return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=64, num_beams=10)
        gen = tokenizer.decode(out[0], skip_special_tokens=True).split("SQL: ")[-1].strip()
        if normalize_sql(gen) == normalize_sql(ref): exact_matches += 1
    score = exact_matches / total

print(f"Final Score ({args.targets}): {score:.4f}")