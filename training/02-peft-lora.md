# Parameter-efficient fine-tuning (PEFT) & LoRA

**Navigate:** [Home](../README.md) · **Previous:** [Fine-tuning & SFT](01-fine-tuning-and-sft.md) · **Next:** [RLHF & DPO](03-alignment-rlhf-dpo.md)

---

## Motivation

Train small **adapters** or **low-rank updates** instead of full matrices—fewer GPUs, less storage.

## LoRA (Low-Rank Adaptation)

Replace update \(\Delta W\) with \(BA\) where \(B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}\), \(r \ll d,k\).

Forward: \(h = W_0 x + B A x\)

```python
import torch
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()
        self.r = r
        self.scaling = alpha / r
        self.lora_a = nn.Linear(in_features, r, bias=False)
        self.lora_b = nn.Linear(r, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x, base_linear):
        return base_linear(x) + self.lora_b(self.lora_a(x)) * self.scaling
```

## Other PEFT

Adapters (bottleneck layers), prefix tuning, IA3, soft prompts.

---

## Conceptual questions

1. Why can a **low-rank** hypothesis work for weight updates in fine-tuning?
2. What hyperparameters dominate LoRA quality (**rank**, **alpha**, **target modules**)?
3. Compare **storage** of full FT vs LoRA for serving many task-specialized heads.
4. When might full fine-tuning still be necessary?

---

**Navigate:** [Home](../README.md) · **Previous:** [Fine-tuning & SFT](01-fine-tuning-and-sft.md) · **Next:** [RLHF & DPO](03-alignment-rlhf-dpo.md)
