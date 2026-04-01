# Scaling laws & LLM families

**Navigate:** [Home](../README.md) · **Previous:** [Positional encoding](../transformers/03-positional-encoding-kv-cache.md) · **Next:** [Pre-training objectives](02-pretraining-objectives.md)

---

## Scale = parameters, data, compute

Empirical **scaling laws** (early OpenAI / Chinchilla work) relate loss to model size \(N\), dataset size \(D\), and compute \(C\)—guiding tradeoffs (e.g., **data-optimal** training).

## Architectures at a glance

- **GPT-style:** decoder-only, causal LM — **dominant for general assistants**.
- **BERT-style:** encoder-only, bi-directional — strong for classification / embeddings.
- **T5 / BART:** encoder–decoder — seq2seq tasks.

## Emergent abilities (debated)

Some capabilities appear suddenly on benchmarks as scale increases; measurement and definitions remain contested.

---

## Conceptual questions

1. Why might doubling params help less if **data** is the bottleneck?
2. What is **Chinchilla-optimal** training in one sentence?
3. Why are decoder-only models convenient for **single-stack** assistant APIs?
4. What is a **mixture-of-experts (MoE)** tradeoff between active params vs total params?

---

**Navigate:** [Home](../README.md) · **Previous:** [Positional encoding](../transformers/03-positional-encoding-kv-cache.md) · **Next:** [Pre-training objectives](02-pretraining-objectives.md)
