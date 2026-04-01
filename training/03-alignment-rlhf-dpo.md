# Alignment: RLHF, preference models, DPO

**Navigate:** [Home](../README.md) · **Previous:** [PEFT & LoRA](02-peft-lora.md) · **Next:** [Prompt engineering](../applications/01-prompt-engineering.md)

---

## RLHF pipeline (high level)

1. **SFT** policy on demonstrations  
2. Train **reward model (RM)** from human preference pairs \((y_w \succ y_l | x)\)  
3. Optimize policy with **PPO** (or similar) to increase reward while staying close to reference (KL penalty)

## Issues

Reward hacking, brittle human labels, costly data collection, instability of RL.

## DPO (Direct Preference Optimization)

Reformulate preference learning to avoid explicit RL loop—optimize policy directly from preferences with a closed-form-like objective deriving from Bradley–Terry / implicit reward.

## Constitutional AI / RLAIF variants

Use model-generated critiques or AI labels as scaffolding—**not** a full substitute for safety validation.

---

## Conceptual questions

1. What is **reward hacking** with a learned reward model?
2. Why include a **KL penalty** to a reference policy in RLHF?
3. What problem does **DPO** simplify compared to PPO-based reward maximization?
4. How can **preference data biases** shape model behavior?

---

**Navigate:** [Home](../README.md) · **Previous:** [PEFT & LoRA](02-peft-lora.md) · **Next:** [Prompt engineering](../applications/01-prompt-engineering.md)
