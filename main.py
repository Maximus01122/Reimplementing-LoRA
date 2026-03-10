from transformers import AutoModelForSequenceClassification
import math

from transformers.models.roberta.modeling_roberta import RobertaSelfAttention

import torch
import torch.nn as nn


# Define the LoRA layer
class LoRALayer(nn.Module):
    def __init__(self, original_layer, r=8, alpha=32):
        super(LoRALayer, self).__init__()
        self.original_layer = original_layer
        # Freeze the original weights
        self.original_layer.weight.requires_grad = False
        if self.original_layer.bias is not None:
            self.original_layer.bias.requires_grad = False

        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # Low-rank matrices
        self.lora_A = nn.Linear(self.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.out_features, bias=False)

        # A is random, B is zero
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.original_layer(x) + self.scaling * self.lora_B(self.lora_A(x))


# Replace key and value projection matrices with LoRA layers
def replace_attention_with_lora(model, lora_rank=8, alpha=8):
    for name, module in model.named_children():
        if isinstance(module, RobertaSelfAttention):
            module.query = LoRALayer(module.query, r=lora_rank, alpha=alpha)
            module.value = LoRALayer(module.value, r=lora_rank, alpha=alpha)
        else:
            # Recursive call for child modules
            replace_attention_with_lora(module, lora_rank, alpha)
    return model


def get_model(model_name="roberta-base", num_labels=2):
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    model.requires_grad_(False)

    replace_attention_with_lora(model)

    #if hasattr(model, "classifier"):
    #    for param in model.classifier.parameters():
    #        param.requires_grad = True

    # 5. Verifizierung (optional, aber gut für dich)
    trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Trainierbare Layer: {trainable_params}")
    return model
