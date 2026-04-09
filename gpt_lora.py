import math
import torch
import torch.nn as nn


class LoRAGPT2_c_attn(nn.Module):
    """Dynamically targets Q, K, and V inside GPT-2's fused attention layer"""

    def __init__(self, original_layer, r, alpha, targets, dropout=0.1):
        super().__init__()
        self.original_layer = original_layer
        self.original_layer.weight.requires_grad = False
        self.hidden_dim = original_layer.weight.shape[0]
        self.scaling = alpha / r
        self.targets = targets

        # A clean fallback just in case you want to test with 0 dropout later
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        if "q" in targets:
            self.lora_A_q = nn.Linear(self.hidden_dim, r, bias=False)
            self.lora_B_q = nn.Linear(r, self.hidden_dim, bias=False)
            nn.init.kaiming_uniform_(self.lora_A_q.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_q.weight)

        if "k" in targets:
            self.lora_A_k = nn.Linear(self.hidden_dim, r, bias=False)
            self.lora_B_k = nn.Linear(r, self.hidden_dim, bias=False)
            nn.init.kaiming_uniform_(self.lora_A_k.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_k.weight)

        if "v" in targets:
            self.lora_A_v = nn.Linear(self.hidden_dim, r, bias=False)
            self.lora_B_v = nn.Linear(r, self.hidden_dim, bias=False)
            nn.init.kaiming_uniform_(self.lora_A_v.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B_v.weight)

    def forward(self, x):
        original_output = self.original_layer(x)
        full_update = torch.zeros_like(original_output)

        # Apply dropout to the input before calculating the low-rank updates
        dropped_x = self.lora_dropout(x)

        if "q" in self.targets:
            full_update[:, :, :self.hidden_dim] = self.lora_B_q(self.lora_A_q(dropped_x)) * self.scaling
        if "k" in self.targets:
            full_update[:, :, self.hidden_dim: 2*self.hidden_dim] = self.lora_B_k(
                self.lora_A_k(dropped_x)) * self.scaling
        if "v" in self.targets:
            full_update[:, :, 2 * self.hidden_dim:] = self.lora_B_v(self.lora_A_v(dropped_x)) * self.scaling

        return original_output + full_update


class LoRAGPT2_c_proj(nn.Module):
    def __init__(self, original_layer, r, alpha, dropout_p=0.1):
        super().__init__()
        self.original_layer = original_layer
        self.original_layer.weight.requires_grad = False
        self.hidden_dim = original_layer.weight.shape[0]
        self.scaling = alpha / r

        # 1. Initialize the dropout layer (or pass through if set to 0)
        self.lora_dropout = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()

        self.lora_A = nn.Linear(self.hidden_dim, r, bias=False)
        self.lora_B = nn.Linear(r, self.hidden_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        original_output = self.original_layer(x)

        # 2. Apply the dropout to 'x' before it enters the LoRA pathway
        dropped_x = self.lora_dropout(x)
        update = self.lora_B(self.lora_A(dropped_x)) * self.scaling

        return original_output + update


def apply_gpt2_lora(model, r, alpha, targets, dropout=0.1):
    for name, module in model.named_modules():
        if "attn.c_attn" in name and any(t in targets for t in ["q", "k", "v"]):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]: parent = getattr(parent, part)
            setattr(parent, parts[-1], LoRAGPT2_c_attn(getattr(parent, parts[-1]), r, alpha, targets, dropout))

        elif "attn.c_proj" in name and "o" in targets:
            parts = name.split(".")
            parent = model
            for part in parts[:-1]: parent = getattr(parent, part)
            setattr(parent, parts[-1], LoRAGPT2_c_proj(getattr(parent, parts[-1]), r, alpha, dropout))
    return model


