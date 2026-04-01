# Optimizers & learning-rate schedules

**Navigate:** [Home](../README.md) · **Previous:** [Activations & regularization](03-activations-regularization.md) · **Next:** [CNNs](05-convolutional-networks.md)

---

## SGD + momentum

\[
v_t = \beta v_{t-1} + \nabla L,\quad \theta_t = \theta_{t-1} - \eta v_t
\]

Momentum smooths noisy gradients.

## Adam / AdamW

Adaptive per-parameter scaling (moving averages of gradient and squared gradient). **AdamW** decouples weight decay from gradient adaptation—common default in Transformers.

```python
import torch.optim as optim

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
```

## Learning-rate schedules

Warmup + cosine decay, step decay, etc. Large LLM training is sensitive to warmup and peak LR.

---

## Conceptual questions

1. Why can **too high** learning rate cause divergence?
2. What does **warmup** aim to fix at the start of Transformer training?
3. Compare SGD with momentum vs Adam in terms of **hyperparameter sensitivity** and **generalization** folklore.
4. What is **gradient noise scale** (rough intuition) in large-batch training?

---

**Navigate:** [Home](../README.md) · **Previous:** [Activations & regularization](03-activations-regularization.md) · **Next:** [CNNs](05-convolutional-networks.md)
