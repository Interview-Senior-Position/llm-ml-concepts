# Prompt engineering

**Navigate:** [Home](../README.md) · **Previous:** [RLHF & DPO](../training/03-alignment-rlhf-dpo.md) · **Next:** [RAG & tools](02-rag-and-tools.md)

---

## Zero-shot vs few-shot

- **Zero-shot:** instruction only.  
- **Few-shot:** include input/output examples in context **without** weight updates.

## Structure

Clear roles (“You are…”), delimiters for sections, explicit output format (JSON schema, bullet limits).

## Example pattern (illustrative)

```
You are a careful assistant. Answer in 3 bullets.
Context:
---
{context}
---
Question: {q}
```

## Pitfalls

Ambiguity, conflicting instructions, over-long prompts pushing irrelevant middle context, sensitivity to phrasing.

---

## Conceptual questions

1. Why might “the odd phrase” in a prompt change outputs even if meaning seems unchanged?
2. When are **few-shot** examples more reliable than describing the task in prose?
3. What is **lost in the middle** (research finding) and why does it matter for RAG?
4. How does **system vs user** message framing affect safety filters in chat APIs?

---

**Navigate:** [Home](../README.md) · **Previous:** [RLHF & DPO](../training/03-alignment-rlhf-dpo.md) · **Next:** [RAG & tools](02-rag-and-tools.md)
