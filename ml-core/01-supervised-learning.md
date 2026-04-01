# Supervised learning

**Navigate:** [Home](../README.md) · **Previous:** [Data & features](../foundations/03-data-and-features.md) · **Next:** [Loss & optimization basics](02-loss-and-optimization-basics.md)

---

## Goal

Learn a mapping \(f_\theta: \mathcal{X} \to \mathcal{Y}\) from labeled examples \(\{(x_i, y_i)\}\) so that \(f_\theta(x)\) predicts \(y\) on new \(x\).

## Regression vs classification

- **Regression:** predict real-valued outputs (e.g., MSE loss).
- **Classification:** predict discrete labels (logistic / softmax + cross-entropy).

## Linear models (baseline intuition)

```python
import numpy as np

# Linear regression closed form (ridge): (X'X + λI)^{-1} X' y
def ridge_fit(X, y, lam=1e-2):
    n_features = X.shape[1]
    a = X.T @ X + lam * np.eye(n_features)
    b = X.T @ y
    w = np.linalg.solve(a, b)
    return w

X = np.random.randn(200, 5)
true_w = np.array([1, -0.5, 0, 2, 0.25])
y = X @ true_w + 0.1 * np.random.randn(200)
w_hat = ridge_fit(X, y)
```

## k-NN (non-parametric contrast)

```python
from sklearn.neighbors import KNeighborsClassifier
# Conceptual API — illustrates instance-based learning
# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(X_train, y_train)
```

Uses stored training points; decision boundaries can be highly flexible; curse of dimensionality hurts in high-D sparse spaces.

---

## Conceptual questions

1. What does the **inductive bias** of a linear model assume about the relationship between features and label?
2. Why might a linear model with many polynomial features behave like a non-linear model yet still be “linear in parameters”?
3. Compare **parametric** models (neural nets) vs **non-parametric** k-NN in terms of memory at inference.
4. What is the Bayes optimal classifier when you know \(P(Y|X)\) exactly?

---

**Navigate:** [Home](../README.md) · **Previous:** [Data & features](../foundations/03-data-and-features.md) · **Next:** [Loss & optimization basics](02-loss-and-optimization-basics.md)
