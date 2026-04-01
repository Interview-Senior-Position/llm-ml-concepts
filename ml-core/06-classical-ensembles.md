# Classical models: trees, ensembles, SVMs

**Navigate:** [Home](../README.md) · **Previous:** [Bias–variance](05-bias-variance-generalization.md) · **Next:** [Neural networks](../deep-learning/01-neural-networks.md)

---

## Decision trees

Recursive axis-aligned splits optimize impurity (Gini, entropy). **High variance**, interpretable.

## Random forests

Bag many deep trees on bootstrap samples; **average** predictions → variance reduction.

```python
from sklearn.ensemble import RandomForestClassifier
# rf = RandomForestClassifier(n_estimators=200, max_depth=None)
# rf.fit(X_train, y_train)
```

## Gradient boosting (XGBoost / LightGBM / CatBoost)

Sequentially add weak learners fitting **negative gradient** of loss (residuals for MSE). Often state-of-tabular-data.

## Support vector machines (kernel)

Find max-margin separator; **kernel trick** maps features implicitly to high-D space.

```python
from sklearn.svm import SVC
# svc = SVC(kernel="rbf", C=1.0, gamma="scale")
```

## When they still matter

Structured tabular data, feature engineering workflows, interpretability, small-data baselines before deep models.

---

## Conceptual questions

1. Why does bagging reduce variance more than bias for unstable learners like deep trees?
2. What is **overfitting** in gradient boosting controlled by (learning rate, depth, estimators)?
3. In one sentence, what does the **RBF kernel** encode about similarity?
4. Why did deep learning surpass hand-crafted pipelines on **raw** images and speech?

---

**Navigate:** [Home](../README.md) · **Previous:** [Bias–variance](05-bias-variance-generalization.md) · **Next:** [Neural networks](../deep-learning/01-neural-networks.md)
