# Positional encoding & KV cache

**Navigate:** [Home](../README.md) · **Previous:** [Transformer architecture](02-transformer-architecture.md) · **Next:** [Scaling & LLM families](../llms/01-scaling-and-families.md)

---

## Why positions?

Self-attention is **permutation invariant** without position information. Add **positional encodings** to token embeddings.

## Sinusoidal (original Transformer)

Fixed sines/cosines at different frequencies; extrapolates to longer lengths imperfectly but no learned params.

## Learned absolute positions

Learn embedding table of length `max_position_embeddings`—common in GPT-style models (**with caveats** beyond trained lengths).

## RoPE (Rotary)

Rotates \(Q,K\) by position-dependent angles—popular in many modern LLMs for relative position bias properties.

## KV cache (autoregressive inference)

During generation, past tokens’ keys and values are **cached** so each new step only computes attention for the new query against full past \(K,V\) incrementally.

---

## Conceptual questions

1. Why does attention without any positional signal treat a sentence as a **bag of tokens** (orderless)?
2. What breaks when you apply a model at sequence lengths **far beyond** its training context?
3. How does a KV cache change per-step **FLOPs** vs naively recomputing full attention each token?
4. What is **ALiBi** or **NTK-aware scaling** at a high level (pick one to explain)?

---

**Navigate:** [Home](../README.md) · **Previous:** [Transformer architecture](02-transformer-architecture.md) · **Next:** [Scaling & LLM families](../llms/01-scaling-and-families.md)
