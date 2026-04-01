# Math for ML (linear algebra & calculus)

**Navigate:** [Home](../README.md) · **Previous:** [Home](../README.md) · **Next:** [Probability & information](02-probability-information.md)

---

## Why it matters

Neural networks are stacks of **linear maps** (matrices) wrapped in **nonlinearities**. Training adjusts parameters by **gradients** of a scalar loss—pure multivariate calculus.

## Vectors, matrices, tensors

- **Vector** \(x \in \mathbb{R}^d\): one feature axis.
- **Matrix** \(W \in \mathbb{R}^{m \times n}\): linear map \(x \mapsto Wx\) when shapes align.
- **Tensor**: generalization to multiple axes (batch, sequence, channels).

### Dot product & norms

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([0.0, 1.0, -1.0])

dot = np.dot(x, y)           # scalar: sum_i x_i y_i
l2 = np.linalg.norm(x, ord=2)
```

Cosine similarity \(\frac{x \cdot y}{\|x\| \|y\|}\) is common in embeddings and retrieval.

## Gradients

For scalar loss \(L(\theta)\), **gradient** \(\nabla_\theta L\) points in the direction of steepest ascent; gradient **descent** steps \(-\eta \nabla L\).

### Chain rule (composition)

If \(L = f(g(\theta))\), then \(\frac{dL}{d\theta} = \frac{df}{dg}\frac{dg}{d\theta}\). Backpropagation is the chain rule applied systematically on a computation graph.

**Snippet — tiny manual backward for \(L = (wx - y)^2\):**

```python
def forward_backward(w, x, y):
    z = w * x
    err = z - y
    loss = err ** 2
    dloss_derr = 2 * err
    dz_dw = x
    dloss_dw = dloss_derr * dz_dw
    return loss, dloss_dw
```

## Eigenvalues (optional intuition)

Symmetric matrices describe quadratic shapes; dominant eigenvectors often align with directions of largest variance (**PCA** intuition).

---

## Conceptual questions

1. Why is matrix multiplication the natural operation for a fully connected layer when you treat one layer’s activations as a vector?
2. What goes wrong if you initialize all weights to zero before training a deep network?
3. Explain in words why the gradient of a loss with respect to a weight tells you how to change that weight to decrease the loss (first-order approximation).
4. How does the chain rule relate to “saving activations during forward pass” in backprop?
5. Why do we often use L2 norm on weight vectors or weight matrices as a **regularizer**?

---

**Navigate:** [Home](../README.md) · **Previous:** [Home](../README.md) · **Next:** [Probability & information](02-probability-information.md)
