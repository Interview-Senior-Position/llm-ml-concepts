# Backpropagation & automatic differentiation

**Navigate:** [Home](../README.md) · **Previous:** [Neural networks](01-neural-networks.md) · **Next:** [Activations & regularization](03-activations-regularization.md)

---

## Computation graph

Operations form a DAG. Forward pass stores intermediates; backward applies chain rule **backward** through edges.

## Autodiff (framework responsibility)

**PyTorch** builds dynamic graph; `loss.backward()` accumulates `.grad` on leaf tensors.

```python
import torch

x = torch.randn(4, requires_grad=True)
y = (x ** 2).sum()
y.backward()
print(x.grad)  # d y / d x = 2 x
```

## Manual two-layer toy

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def twolayer_forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    return z1, a1, z2

# Gradients derived via chain rule — framework does this at scale
```

## Memory

Backward often needs saved activations; checkpointing trades compute for memory (important in large Transformers).

---

## Conceptual questions

1. Why does vanishing gradient happen in deep **sigmoid** networks?
2. What problem does **gradient clipping** address?
3. How does **mixed precision** interact with numerical stability in backward passes?
4. What is the difference between **symbolic** differentiation and **autodiff** as used in DL frameworks?

---

**Navigate:** [Home](../README.md) · **Previous:** [Neural networks](01-neural-networks.md) · **Next:** [Activations & regularization](03-activations-regularization.md)
