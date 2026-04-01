# Metrics & validation

**Navigate:** [Home](../README.md) · **Previous:** [Unsupervised learning](03-unsupervised-learning.md) · **Next:** [Bias–variance](05-bias-variance-generalization.md)

---

## Classification metrics

- **Accuracy:** correct / total (misleading with imbalance).
- **Precision / Recall / F1:** tradeoffs for positive class detection.
- **ROC-AUC:** discrimination across thresholds.

```python
import numpy as np

def precision_recall_f1(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return prec, rec, f1
```

## Regression metrics

MAE, RMSE, \(R^2\); choose based on business cost of errors.

## Cross-validation

**k-fold:** split data into \(k\) parts; train on \(k-1\), validate on rotating holdout; average scores.

Reduces variance of metric vs single split when data is limited.

## Confidence intervals

Report uncertainty (bootstrap, multiple seeds) especially for LLM evals where variance is high.

---

## Conceptual questions

1. When is accuracy a misleading metric?
2. Why might a model with higher validation accuracy still be worse in production?
3. What is the difference between **hyperparameter tuning** on validation vs **model selection** cheating with test data?
4. For generative models, why do traditional classification metrics not capture “fluency” or “factuality”?

---

**Navigate:** [Home](../README.md) · **Previous:** [Unsupervised learning](03-unsupervised-learning.md) · **Next:** [Bias–variance](05-bias-variance-generalization.md)
