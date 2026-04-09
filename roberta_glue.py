import os
import argparse
import numpy as np
import torch
import evaluate
from datasets import load_dataset
from transformers import (
    RobertaTokenizer,
    Trainer,
    TrainingArguments,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from roberta_lora import replace_attention_with_lora

# 0. Setup Arguments
parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, required=True, help="Dataset name (e.g., rte, mnli)")
parser.add_argument("--transfer", action="store_true", help="Use MNLI as baseline for MRPC/RTE/STSB")
args = parser.parse_args()

DATASET_NAME = args.name.lower().replace("-", "")
METRIC_NAME = "stsb" if DATASET_NAME == "stsb" else DATASET_NAME
HF_DATASET_NAME = "stsb" if DATASET_NAME == "stsb" else DATASET_NAME

MODEL_NAME = "roberta-base"
MNLI_PATH = "/workspace/best_model_mnli"
TRANSFER_TASKS = ["mrpc", "rte", "stsb"]

lora_hparams = {
    "mnli": {"bs": 16, "epochs": 30, "lr": 5e-4, "metric": "accuracy"},
    "sst2": {"bs": 16, "epochs": 60, "lr": 5e-4, "metric": "accuracy"},
    "mrpc": {"bs": 16, "epochs": 30, "lr": 4e-4, "metric": "accuracy"},
    "cola": {"bs": 32, "epochs": 80, "lr": 4e-4, "metric": "matthews_correlation"},
    "rte": {"bs": 32, "epochs": 80, "lr": 5e-4, "metric": "accuracy"},
    "stsb": {"bs": 16, "epochs": 40, "lr": 4e-4, "metric": "pearson"},
    "qnli": {"bs": 32, "epochs": 25, "lr": 4e-4, "metric": "accuracy"},
    "qqp": {"bs": 16, "epochs": 25, "lr": 5e-4, "metric": "accuracy"},
    "wnli": {"bs": 32, "epochs": 80, "lr": 4e-4, "metric": "accuracy"},
}

task_config = lora_hparams[DATASET_NAME]
metric = evaluate.load("glue", METRIC_NAME)
tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
raw_datasets = load_dataset("glue", HF_DATASET_NAME)


# 2. Data Preparation
def tokenize_function(examples):
    task_to_keys = {
        "cola": ("sentence", None), "mnli": ("premise", "hypothesis"),
        "mrpc": ("sentence1", "sentence2"), "rte": ("sentence1", "sentence2"),
        "sst2": ("sentence", None), "stsb": ("sentence1", "sentence2"),
        "qnli": ("question", "sentence"), "qqp": ("question1", "question2"),
        "wnli": ("sentence1", "sentence2"),
    }
    s1, s2 = task_to_keys[DATASET_NAME]
    args_in = (examples[s1],) if s2 is None else (examples[s1], examples[s2])
    return tokenizer(*args_in, truncation=True, padding="max_length", max_length=128)


tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

# 4. Model Initialization & Corrected Weight Loading
is_transfer_run = args.transfer and DATASET_NAME in TRANSFER_TASKS
mode_suffix = "transfer" if is_transfer_run else "plain"

is_regression = DATASET_NAME == "stsb"
num_labels = 1 if is_regression else (3 if DATASET_NAME == "mnli" else 2)

# STEP A: Always load the raw architecture first
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    ignore_mismatched_sizes=True
)

# STEP B: Inject LoRA layers immediately
model = replace_attention_with_lora(model, lora_rank=8, alpha=8)
# STEP C: If transferring, manually apply weights to those new layers
if is_transfer_run:
    print(f"--- Loading MNLI LoRA weights from {MNLI_PATH} ---")

    # Support both file formats
    weights_path_safetensors = os.path.join(MNLI_PATH, "model.safetensors")
    weights_path_bin = os.path.join(MNLI_PATH, "pytorch_model.bin")

    if os.path.exists(weights_path_safetensors):
        from safetensors.torch import load_file

        state_dict = load_file(weights_path_safetensors)
    elif os.path.exists(weights_path_bin):
        state_dict = torch.load(weights_path_bin, map_location="cpu")
    else:
        raise FileNotFoundError(f"Could not find MNLI weights in {MNLI_PATH}")

    # Filter out classifier weights (MNLI 3-class != Target 1/2-class)
    # keeps the backbone and LoRA layers but starts the head fresh
    state_dict = {k: v for k, v in state_dict.items() if "classifier" not in k}
    # strict=False allows the classifier to remain randomly initialized
    msg = model.load_state_dict(state_dict, strict=False)
    print(f"Load status: {msg}")

# 5. Freeze Strategy
for param in model.parameters():
    param.requires_grad = False

# Only training LoRA matrices and the task-specific head
for name, param in model.named_parameters():
    if "lora_" in name or "classifier" in name:
        param.requires_grad = True

model.config.problem_type = "regression" if is_regression else "single_label_classification"

eval_split = "validation_matched" if DATASET_NAME == "mnli" else "validation"

training_args = TrainingArguments(
    output_dir=f"/workspace/results_{DATASET_NAME}_{mode_suffix}",
    num_train_epochs=task_config["epochs"],
    learning_rate=task_config["lr"],
    per_device_train_batch_size=task_config["bs"],
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model=task_config['metric'],
    save_total_limit=1,
    fp16=True,
    report_to="none"
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets[eval_split],
    compute_metrics=lambda p: metric.compute(
        predictions=np.squeeze(p.predictions) if is_regression else np.argmax(p.predictions, axis=-1),
        references=p.label_ids
    ),
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
)

trainer.train()

if DATASET_NAME == "mnli":
    trainer.save_model(MNLI_PATH)
    print(f"MNLI Best Model saved to {MNLI_PATH}")
