# Data, features, and labels

**Navigate:** [Home](../README.md) · **Previous:** [Probability & information](02-probability-information.md) · **Next:** [Supervised learning](../ml-core/01-supervised-learning.md)

---

## Dataset as random process

We imagine data \((x_i, y_i)\) drawn from a joint distribution \(P(X,Y)\). **Learning** means finding a function (or distribution) that approximates useful aspects of \(P\).

## Features

- **Tabular**: columns (numeric, categorical).
- **Images**: pixels or patches.
- **Text**: characters, subwords, tokens.

**Standardization** (zero mean, unit variance per feature) often helps gradient-based training:

```python
import numpy as np

X = np.random.randn(500, 3) * np.array([10, 1, 0.5]) + np.array([100, 0, -2])
mean = X.mean(axis=0)
std = X.std(axis=0)
X_norm = (X - mean) / (std + 1e-8)
```

## Labels

- **Regression**: \(y \in \mathbb{R}^k\).
- **Classification**: discrete classes; sometimes multi-label.
- **Sequences** (NLP): token sequences, spans, or next-token targets.

## Train / validation / test

- **Train**: fit parameters.
- **Validation**: tune hyperparameters and early stopping.
- **Test**: final unbiased estimate (use sparingly).

Data leakage (information from test/validation entering training) silently inflates scores.

---

## Conceptual questions

1. Give an example of **data leakage** in building an NLP dataset.
2. Why is a fixed test set not enough if you iterated model choices based on test accuracy many times?
3. When might standardizing inputs hurt more than help?
4. What is the difference between **interpolation** (memorizing training) and **extrapolation** (new regions of input space)?

---

**Navigate:** [Home](../README.md) · **Previous:** [Probability & information](02-probability-information.md) · **Next:** [Supervised learning](../ml-core/01-supervised-learning.md)
