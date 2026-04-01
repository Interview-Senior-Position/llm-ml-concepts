# Unsupervised learning

**Navigate:** [Home](../README.md) · **Previous:** [Loss & optimization basics](02-loss-and-optimization-basics.md) · **Next:** [Metrics & validation](04-metrics-and-validation.md)

---

## Goals without labels

Discover structure: clusters, low-dimensional manifolds, densities, or representations useful downstream.

## Clustering (k-means intuition)

Partition points into \(k\) clusters by iteratively assigning to nearest centroid and updating centroids.

```python
import numpy as np

def kmeans(X, k, max_iter=50, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=k, replace=False)
    centers = X[idx].copy()
    for _ in range(max_iter):
        dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = dist.argmin(axis=1)
        new_centers = np.array([X[labels == j].mean(axis=0) for j in range(k)])
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return labels, centers
```

## Dimensionality reduction (PCA sketch)

Find orthogonal directions of maximum variance; projects data to capture energy in top components.

## Anomaly / density

Estimate whether \(x\) is probable under a model (Gaussian mixture, autoencoders with reconstruction error, etc.).

**Connection to LLMs:** **Self-supervised** pre-training (predict masked or next token) learns representations without explicit human labels on every token.

---

## Conceptual questions

1. Why can k-means get stuck in poor local minima depending on initialization?
2. What assumption does PCA make about structure in data?
3. How is **self-supervised** learning “unsupervised” yet still uses **pseudo-labels** from the data itself?
4. Give an example where clustering in raw pixel space behaves poorly compared to learned features.

---

**Navigate:** [Home](../README.md) · **Previous:** [Loss & optimization basics](02-loss-and-optimization-basics.md) · **Next:** [Metrics & validation](04-metrics-and-validation.md)
