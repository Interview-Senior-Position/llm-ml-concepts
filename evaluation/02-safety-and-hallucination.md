# Hallucination, safety, and misuse

**Navigate:** [Home](../README.md) · **Previous:** [Evaluating LLMs](01-evaluating-llms.md) · **Next:** [ML systems & efficiency](../systems/01-ml-systems-and-efficiency.md)

---

## Hallucination

Confident outputs **unsupported** by input or facts. Distinct types: intrinsic vs extrinsic; mitigations: RAG, citation, constrained decoding, uncertainty estimation (partial).

## Alignment & safety layers

- Pre-training data curation  
- Post-training (RLHF/DPO)  
- Runtime filters (moderation classifiers)  
- System prompts & tool policies  

## Jailbreaking & prompt injection

Users adversarially manipulate prompts to bypass policies; retrieval can import untrusted instructions.

## Privacy

Memorization of training data; PII leakage risks.

---

## Conceptual questions

1. Why does **next-token prediction** not equal “truth modeling”?
2. Give an example where **calibration** (probabilities reflecting correctness) fails for chat models.
3. What is **reward over-optimization** in safety contexts?
4. Why is **layered defense** preferred over a single perfect filter?

---

**Navigate:** [Home](../README.md) · **Previous:** [Evaluating LLMs](01-evaluating-llms.md) · **Next:** [ML systems & efficiency](../systems/01-ml-systems-and-efficiency.md)
