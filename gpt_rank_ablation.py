import os
import argparse
import subprocess
import torch
from datasets import load_dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed
)

from gpt_lora import apply_gpt2_lora

# 1. Setup & Args
parser = argparse.ArgumentParser()
parser.add_argument("--rank", type=int, required=True, help="LoRA Rank")
args = parser.parse_args()

MODEL_NAME = "gpt2-medium"
LORA_R = args.rank
LORA_ALPHA = 32
LORA_DROPOUT = 0.1  # Added dropout specifically for E2E dataset per the paper
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 2e-4
MAX_LENGTH = 128

set_seed(42)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# 3. Data Loading with Joint LM Objective & Correct Masking
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

urls = {"train": "https://raw.githubusercontent.com/tuetschek/e2e-dataset/master/trainset.csv",
        "test": "https://raw.githubusercontent.com/tuetschek/e2e-dataset/master/testset.csv"}
raw_datasets = load_dataset("csv", data_files=urls)


def preprocess_joint_lm(examples):
    final_input_ids, final_labels, final_attention_mask = [], [], []
    for mr, ref in zip(examples["mr"], examples["ref"]):
        # Joint LM: We calculate loss over both the prompt and the target
        ins = tokenizer.encode(f"Input: {mr}\nOutput: {ref}{tokenizer.eos_token}", add_special_tokens=False)

        seq_len = len(ins)
        padded_ins = ins[:MAX_LENGTH] + [tokenizer.pad_token_id] * max(0, MAX_LENGTH - seq_len)

        # Labels match inputs exactly. Mask only the padding tokens with -100
        lbs = ins[:MAX_LENGTH] + [-100] * max(0, MAX_LENGTH - seq_len)

        # Attention mask is strictly 1 for valid tokens and 0 for padding.
        # (This prevents accidentally masking out the EOS token).
        attn_mask = [1] * min(seq_len, MAX_LENGTH) + [0] * max(0, MAX_LENGTH - seq_len)

        final_input_ids.append(padded_ins)
        final_labels.append(lbs)
        final_attention_mask.append(attn_mask)

    return {"input_ids": final_input_ids, "labels": final_labels, "attention_mask": final_attention_mask}


tokenized_dataset = raw_datasets.map(preprocess_joint_lm, batched=True,
                                     remove_columns=raw_datasets["train"].column_names)

# 4. Training
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
for param in model.parameters(): param.requires_grad = False
model = apply_gpt2_lora(alpha=LORA_ALPHA, r=LORA_R, model=model, targets=['q', 'v'], dropout=LORA_DROPOUT)


for n, p in model.named_parameters():
    if "lora_" in n: p.requires_grad = True

training_args = TrainingArguments(
    output_dir=f"./results_r{LORA_R}", per_device_train_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS, learning_rate=LEARNING_RATE, weight_decay=0.01,
    warmup_steps=500, label_smoothing_factor=0.1, fp16=(DEVICE.type == "cuda"),
    eval_strategy="epoch", save_strategy="no", report_to="none"
)

trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_dataset["train"],
                  eval_dataset=tokenized_dataset["validation"], data_collator=DataCollatorWithPadding(tokenizer))

trainer.train()
v_loss = trainer.evaluate()['eval_loss']
print(f"\n--- Validation Loss: {v_loss:.4f} ---")


# 5. Generative Evaluation Exporter (Official Format)
def generate_and_export_e2e_format(model, tokenizer, raw_val, pred_file="preds.txt", ref_file="refs.txt"):
    model.eval()
    model.to(DEVICE)

    # Group references by unique MR
    grouped_refs = {}
    for item in raw_val:
        if item['mr'] not in grouped_refs: grouped_refs[item['mr']] = []
        grouped_refs[item['mr']].append(item['ref'])

    mrs = list(grouped_refs.keys())

    print(f"--- Generating for {len(mrs)} unique MRs (Beam Search 10) ---")

    with open(pred_file, "w", encoding="utf-8") as f_pred, open(ref_file, "w", encoding="utf-8") as f_ref:
        for mr in mrs:
            # 1. Format References (Sentences separated by newlines, an empty line between unique MRs)
            for ref in grouped_refs[mr]:
                f_ref.write(ref.replace('\n', ' ').strip() + "\n")
            f_ref.write("\n")

            # 2. Format Predictions (Exactly one prediction per unique MR)
            inputs = tokenizer(f"Input: {mr}\nOutput: ", return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=64, num_beams=10,
                                     length_penalty=0.9, no_repeat_ngram_size=4,
                                     eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)

            gen_text = tokenizer.decode(out[0], skip_special_tokens=True).split("Output: ")[-1].strip()
            f_pred.write(gen_text.replace('\n', ' ') + "\n")


# Run Export
PRED_PATH, REF_PATH = "preds.txt", "refs.txt"
generate_and_export_e2e_format(model, tokenizer, raw_datasets["validation"], PRED_PATH, REF_PATH)


# 6. Execute Official E2E Metrics
def run_official_e2e_metrics(pred_file, ref_file):
    # Clone the official evaluation repository if not present
    if not os.path.exists("e2e-metrics"):
        print("\nDownloading official E2E evaluation scripts...")
        subprocess.run(["git", "clone", "https://github.com/tuetschek/e2e-metrics.git"])

    print("\nRunning official E2E metrics...\n")
    # measure_scores.py requires system output as the first arg and references as the second
    result = subprocess.run(
        ["python", "e2e-metrics/measure_scores.py", ref_file, pred_file],
        capture_output=True, text=True
    )
    print(result.stdout)


run_official_e2e_metrics(PRED_PATH, REF_PATH)