import torch
from transformers import RobertaTokenizer, Trainer, TrainingArguments, DataCollatorWithPadding
from datasets import load_dataset
from main import get_model  # Assuming this is your LoRA injection script
import numpy as np
import evaluate


# Mapping the GLUE task to its required number of labels
def get_num_labels(task):
    if task == "mnli":
        return 3
    if task == "sts-b":
        return 1
    return 2


# --- CONFIGURATION ---
DATASET_NAME = "cola"  # Options: "mnli", "sst2", "mrpc", "cola", "qnli", "qqp", "rte", "sts-b"
MODEL_NAME = "roberta-base"

# Hyperparameters mapped directly from Table 9 and Tabl2 2 for RoBERTa base LoRA
lora_hparams = {
    "mnli":  {"bs": 16, "epochs": 30, "lr": 5e-4, "metric": "accuracy"},
    "sst2":  {"bs": 16, "epochs": 60, "lr": 5e-4, "metric": "accuracy"},
    "mrpc":  {"bs": 16, "epochs": 30, "lr": 4e-4, "metric": "accuracy"},
    "cola":  {"bs": 32, "epochs": 80, "lr": 4e-4, "metric": "matthews_correlation"},
    "qnli":  {"bs": 32, "epochs": 25, "lr": 4e-4, "metric": "accuracy"},
    "qqp":   {"bs": 16, "epochs": 25, "lr": 5e-4, "metric": "accuracy"},
    "rte":   {"bs": 32, "epochs": 80, "lr": 5e-4, "metric": "accuracy"},
    "sts-b": {"bs": 16, "epochs": 40, "lr": 4e-4, "metric": "pearson"},
}

current_task = lora_hparams[DATASET_NAME]
num_labels = get_num_labels(DATASET_NAME)
model = get_model(MODEL_NAME, num_labels=num_labels)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable Parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device(
    "cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# --- DATA PREPROCESSING ---
dataset = load_dataset("glue", DATASET_NAME)

# Add this after loading your dataset
metric = evaluate.load("glue", DATASET_NAME)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)


def tokenize_function(examples):
    # Task-specific key mapping
    task_keys = {
        "cola": ("sentence", None),
        "sst2": ("sentence", None),
        "mrpc": ("sentence1", "sentence2"),
        "qqp": ("sentence1", "sentence2"),
        "rte": ("sentence1", "sentence2"),
        "qnli": ("question", "sentence"),
        "mnli": ("premise", "hypothesis"),
        "sts-b": ("sentence1", "sentence2"),
    }

    key1, key2 = task_keys[DATASET_NAME]

    if key2 is not None:
        return tokenizer(examples[key1], examples[key2], padding="max_length", truncation=True, max_length=128)
    return tokenizer(examples[key1], padding="max_length", truncation=True, max_length=128)


tokenized_datasets = dataset.map(tokenize_function, batched=True)

# --- TRAINING ARGUMENTS ---
# Training configuration
training_args = TrainingArguments(
    output_dir=f"./results_{DATASET_NAME}",
    num_train_epochs=current_task["epochs"],
    learning_rate=current_task["lr"],
    per_device_train_batch_size=current_task["bs"],
    per_device_eval_batch_size=current_task["bs"],
    warmup_ratio=0.06,
    lr_scheduler_type="linear",
    weight_decay=0.01,
    logging_steps=50,

    # --- FIX START ---
    eval_strategy="epoch",  # Run eval at the end of every epoch
    save_strategy="epoch",  # Save a checkpoint at the end of every epoch
    load_best_model_at_end=True,  # This now works because strategies match
    save_total_limit=2,  # ESSENTIAL for Mac: prevents filling your SSD
    # -----------------
    metric_for_best_model=current_task['metric'],
    greater_is_better=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"] if DATASET_NAME != "mnli" else tokenized_datasets[
        "validation_matched"],
    compute_metrics=compute_metrics,  # CRITICAL: Adds accuracy reporting
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),  # Ensures dynamic padding works
)

print(f"Starting fine-tuning for {DATASET_NAME}...")
trainer.train()
print("Training Completed")
