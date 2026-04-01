# Loss functions & optimization basics

**Navigate:** [Home](../README.md) · **Previous:** [Supervised learning](01-supervised-learning.md) · **Next:** [Unsupervised learning](03-unsupervised-learning.md)

---

## Empirical risk minimization

Minimize average loss on training data:

\[
\min_\theta \frac{1}{N} \sum_{i=1}^N \ell(f_\theta(x_i), y_i) + \lambda \Omega(\theta)
\]

## Common losses

| Setting | Loss | Sketch |
|--------|------|--------|
| Regression | MSE \(\| \hat{y} - y\|^2\) | Penalize squared error |
| Binary classification | Log loss | \(-y\log\hat{p} - (1-y)\log(1-\hat{p})\) |
| Multi-class | Cross-entropy | \(-\log \hat{p}_{y^*}\) |

**MSE snippet:**

```python
import numpy as np

def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)
```

**Softmax + cross-entropy (conceptual):**

```python
import numpy as np

def softmax(z):
    z = z - np.max(z)  # stability
    e = np.exp(z)
    return e / np.sum(e)

def nll_loss(logits, target_index):
    p = softmax(logits)
    return -np.log(p[target_index] + 1e-12)
```

## Gradient descent

\(\theta \leftarrow \theta - \eta \nabla_\theta \hat{L}\). **Batch** (full data), **mini-batch** (stochastic estimates), **SGD** (batch size 1 variants).

## Convexity (context)

Linear models with convex losses have **global** optima; deep nets are generally **non-convex** yet optimizable in practice with large overparameterized regimes.

---

## Conceptual questions

1. Why is MSE sensitive to outliers compared to absolute (L1) error?
2. What role does the **softmax** play before cross-entropy?
3. Why do we use mini-batches instead of always computing the gradient on the full dataset?
4. What is **regularization** \(\Omega(\theta)\) trying to prevent?

---

**Navigate:** [Home](../README.md) · **Previous:** [Supervised learning](01-supervised-learning.md) · **Next:** [Unsupervised learning](03-unsupervised-learning.md)
