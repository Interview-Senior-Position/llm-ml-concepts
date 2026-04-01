# Fine-tuning & supervised fine-tuning (SFT)

**Navigate:** [Home](../README.md) · **Previous:** [Decoding & sampling](../llms/04-decoding-and-sampling.md) · **Next:** [PEFT & LoRA](02-peft-lora.md)

---

## Full fine-tuning

Update **all** weights on a task dataset. Risk: catastrophic forgetting, high compute.

## SFT for chat

Train on (instruction, response) pairs so base LM follows dialogs, safety styles, tool formats.

**Pseudo-dataset row:**

```json
{
  "messages": [
    {"role": "user", "content": "Explain gradient descent briefly."},
    {"role": "assistant", "content": "Gradient descent iteratively..."}
  ]
}
```

## Learning rate

Often **much smaller** than pre-training LR; careful warmup and early stopping.

---

## Conceptual questions

1. What is **catastrophic forgetting** and when is it problematic?
2. Why might you **freeze** lower layers during fine-tuning?
3. How does **data quality** dominate clever algorithms in post-training?
4. What’s the difference between **continued pretraining** domain adaptation vs **instruction** SFT?

---

**Navigate:** [Home](../README.md) · **Previous:** [Decoding & sampling](../llms/04-decoding-and-sampling.md) · **Next:** [PEFT & LoRA](02-peft-lora.md)
