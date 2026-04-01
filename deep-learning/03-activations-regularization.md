# Activations, normalization, dropout

**Navigate:** [Home](../README.md) · **Previous:** [Backpropagation](02-backpropagation-autodiff.md) · **Next:** [Optimizers](04-optimizers-and-schedules.md)

---

## Activation functions

- **ReLU:** \(\max(0,x)\) — sparse, fast; **dead ReLU** if always negative.
- **GELU, Swish:** smooth; common in Transformers.
- **Sigmoid / tanh:** bounded; older RNNs; still in gates.

## Batch Normalization

Normalize activations over batch (per channel) with learnable scale/shift; stabilizes training; behavior differs train vs eval.

```python
import torch.nn as nn

bn = nn.BatchNorm1d(128)
```

## Layer Normalization

Normalize across features for **each sample** — standard in Transformers (stability across variable-length batches when applied correctly inside blocks).

## Dropout

Randomly zero units during training; approximate ensemble; disabled at inference.

---

## Conceptual questions

1. Why is LayerNorm often preferred over BatchNorm in Transformers?
2. What is **covariate shift** and how do normalization layers mitigate internal covariate shift arguments?
3. Why does dropout not apply the same random mask at test time?
4. Compare **weight decay** (L2) with dropout as regularizers.

---

**Navigate:** [Home](../README.md) · **Previous:** [Backpropagation](02-backpropagation-autodiff.md) · **Next:** [Optimizers](04-optimizers-and-schedules.md)
