# Bias, variance, and generalization

**Navigate:** [Home](../README.md) · **Previous:** [Metrics & validation](04-metrics-and-validation.md) · **Next:** [Classical ensembles](06-classical-ensembles.md)

---

## Decomposition (informal)

Prediction error often discussed as:

- **Bias:** systematic error from too-simple model (underfitting).
- **Variance:** sensitivity to training sample noise (overfitting).
- **Noise:** irreducible label noise.

## Overfitting vs underfitting

- **Underfit:** train and validation error both high.
- **Overfit:** train error low, validation error high.

## Capacity & regularization

More parameters / depth increase **capacity**. **Regularization** (weight decay, dropout, early stopping, data augmentation) constrains effective capacity.

## Double descent (modern note)

In overparameterized regimes, classical U-shaped risk curve can **bend** again; storytelling is nuanced—still motivates careful empirical protocol.

---

## Conceptual questions

1. Draw or describe a learning curve where the model clearly overfits.
2. Why can **early stopping** act like L2 regularization?
3. How does more **training data** typically affect variance?
4. Why might a huge transformer **memorize** training yet still generalize on benchmarks (superficial vs true generalization debates)?

---

**Navigate:** [Home](../README.md) · **Previous:** [Metrics & validation](04-metrics-and-validation.md) · **Next:** [Classical ensembles](06-classical-ensembles.md)
