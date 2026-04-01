# Neural networks & forward pass

**Navigate:** [Home](../README.md) · **Previous:** [Classical ensembles](../ml-core/06-classical-ensembles.md) · **Next:** [Backpropagation](02-backpropagation-autodiff.md)

---

## Layered function

A feedforward network composes affine maps and nonlinearities:

\[
h^{(l)} = \sigma\big(W^{(l)} h^{(l-1)} + b^{(l)}\big)
\]

**Universal approximation:** wide enough single-hidden-layer nets can approximate many functions (under mild assumptions); depth often improves efficiency and compositionality.

## PyTorch-style snippet

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)

x = torch.randn(32, 784)
logits = model(x)  # (32, 10)
```

## Nonlinearities

Without \(\sigma\), stacking linear layers collapses to a single linear map (for affine composition).

---

## Conceptual questions

1. Why can depth reduce the number of parameters needed for some functions compared to a shallow net?
2. What is the output of `nn.Linear` called before softmax in classification?
3. Explain **width** vs **depth** tradeoffs at a high level.
4. Why are ReLU-family activations common in modern deep nets?

---

**Navigate:** [Home](../README.md) · **Previous:** [Classical ensembles](../ml-core/06-classical-ensembles.md) · **Next:** [Backpropagation](02-backpropagation-autodiff.md)
