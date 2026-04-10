import math
import torch.nn as nn
from transformers.models.roberta.modeling_roberta import RobertaSelfAttention, RobertaSelfOutput


class LoRALinear(nn.Module):
    def __init__(self, original_layer, r=8, alpha=8):
        super(LoRALinear, self).__init__()
        self.original_layer = original_layer
        self.original_layer.weight.requires_grad = False
        if self.original_layer.bias is not None:
            self.original_layer.bias.requires_grad = False

        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.lora_A = nn.Linear(self.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.original_layer(x) + self.scaling * self.lora_B(self.lora_A(x))


def replace_attention_with_lora(model, target_modules=['query', 'value'], lora_rank=8, alpha=8):
    for name, module in model.named_children():

        # 1. Handle Q, K, V inside SelfAttention
        if isinstance(module, RobertaSelfAttention):
            if 'query' in target_modules:
                module.query = LoRALinear(module.query, r=lora_rank, alpha=alpha)
            if 'key' in target_modules:
                module.key = LoRALinear(module.key, r=lora_rank, alpha=alpha)  # Fixed
            if 'value' in target_modules:
                module.value = LoRALinear(module.value, r=lora_rank, alpha=alpha)  # Deduplicated

        elif isinstance(module, RobertaSelfOutput):
            if 'output' in target_modules:
                module.dense = LoRALinear(module.dense, r=lora_rank, alpha=alpha)  # Fixed

        else:
            # Fixed recursive signature
            replace_attention_with_lora(module, target_modules=target_modules, lora_rank=lora_rank, alpha=alpha)

    return model