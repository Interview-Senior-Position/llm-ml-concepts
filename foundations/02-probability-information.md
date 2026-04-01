# Probability & information theory

**Navigate:** [Home](../README.md) · **Previous:** [Math for ML](01-math-for-ml.md) · **Next:** [Data & features](03-data-and-features.md)

---

## Random variables & expectations

- **Expectation** \(E[X]\): long-run average under a distribution.

```python
import numpy as np

p = np.array([0.2, 0.5, 0.3])   # P(Y=0), P(Y=1), P(Y=2)
y_vals = np.array([0, 1, 2])
expected_y = np.sum(p * y_vals)
```

## Likelihood & cross-entropy

For classification, models often output **probabilities** \(\hat{p}(y)\). The negative log-likelihood for the true class \(y^*\) is \(-\log \hat{p}(y^*)\).

**Average cross-entropy** over examples:

```python
import numpy as np

def cross_entropy(probs, targets_one_hot):
    # probs: (N, C) rows sum to 1; targets_one_hot same shape
    return -np.mean(np.sum(targets_one_hot * np.log(probs + 1e-12), axis=1))
```

This connects directly to the **softmax + cross-entropy** loss used in deep classifiers and (in different form) language modeling.

## KL divergence (intuition)

\(\mathrm{KL}(P \| Q)\) measures how one distribution \(Q\) differs from reference \(P\). Non-negative; zero iff \(P=Q\) (discrete case, full support caveats apply). Used in variational inference, RL (policy regularization), and some alignment objectives.

## Entropy

\(H(X) = - \sum_x P(x)\log P(x)\): average surprise. High entropy ≈ flatter distribution.

## Bayes’ rule (quick)

\(P(A|B) = \frac{P(B|A)P(A)}{P(B)}\). Foundation for Bayesian models and some interpretability arguments about “belief updates.”

---

## Conceptual questions

1. Why does minimizing cross-entropy encourage the model to assign high probability to the correct class?
2. What happens to cross-entropy if the model assigns probability near zero to the true class?
3. In one sentence, how is maximum likelihood estimation related to minimizing cross-entropy for a softmax classifier?
4. Why might you care about **calibrated** probabilities vs raw logits in production?

---

**Navigate:** [Home](../README.md) · **Previous:** [Math for ML](01-math-for-ml.md) · **Next:** [Data & features](03-data-and-features.md)
