# Context length & long-context models

**Navigate:** [Home](../README.md) · **Previous:** [Pre-training objectives](02-pretraining-objectives.md) · **Next:** [Decoding & sampling](04-decoding-and-sampling.md)

---

## Context window

Max tokens the model can attend to in one forward. Larger windows enable more in-context retrieval—but **quadratic** attention cost in full attention.

## Positional extrapolation

Train on length \(L_{\text{train}}\); deploy at \(L_{\text{test}} > L_{\text{train}}\) requires careful positional schemes (RoPE scaling, etc.).

## Memory at inference

KV cache size grows with context × layers × hidden size × precision.

## Alternatives

Sliding windows, sparse patterns, **linear attention** approximations, retrieval augmentation (RAG).

---

## Conceptual questions

1. Why does attention cost scale badly with sequence length in standard Transformers?
2. What is the difference between **training** with long sequences vs **fine-tuning** for longer context after short-context pretrain?
3. How does RAG change the need for extremely long native context?
4. Name one failure mode when the prompt exceeds the model’s context.

---

**Navigate:** [Home](../README.md) · **Previous:** [Pre-training objectives](02-pretraining-objectives.md) · **Next:** [Decoding & sampling](04-decoding-and-sampling.md)
