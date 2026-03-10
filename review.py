import torch

# This bypasses the security check
args = torch.load("results/cola/best_model_cola/training_args.bin", weights_only=False)

# Access your hyperparameters
print(f"Learning Rate used: {args}")
print(f"Epochs trained: {args.num_train_epochs}")