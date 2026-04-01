# Evaluating LLMs

**Navigate:** [Home](../README.md) · **Previous:** [Agents](../applications/03-agents-and-planning.md) · **Next:** [Safety & hallucination](02-safety-and-hallucination.md)

---

## Benchmarks

MMLU, GSM8K, HumanEval, etc.—each measures narrow slices; **overfitting** to benchmarks is a community concern.

## Automatic metrics

BLEU/ROUGE: n-gram overlap (limited for creative text). **Perplexity** for LMs with caveats across tokenizers.

## LLM-as-judge

Fast scalability; biases toward verbose, self-preferential styles—use cautiously with calibration.

## Human eval

Gold standard for subjective quality; expensive; annotator guidelines matter.

```python
import random

def bootstrap_mean(scores, n=1000, seed=0):
    rng = random.Random(seed)
    m = len(scores)
    means = []
    for _ in range(n):
        sample = [scores[rng.randrange(m)] for _ in range(m)]
        means.append(sum(sample) / m)
    means.sort()
    low = means[int(0.025 * n)]
    high = means[int(0.975 * n)]
    return low, high
```

---

## Conceptual questions

1. Why can a model score high on **closed-book QA** yet hallucinate in deployment?
2. What is **data contamination** of benchmarks?
3. Compare **pointwise** scoring vs **pairwise** preference evaluation.
4. Why track **latency and cost** alongside accuracy for product LLMs?

---

**Navigate:** [Home](../README.md) · **Previous:** [Agents](../applications/03-agents-and-planning.md) · **Next:** [Safety & hallucination](02-safety-and-hallucination.md)
