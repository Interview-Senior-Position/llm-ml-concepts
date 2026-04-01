# Agents & planning

**Navigate:** [Home](../README.md) · **Previous:** [RAG & tools](02-rag-and-tools.md) · **Next:** [Evaluating LLMs](../evaluation/01-evaluating-llms.md)

---

## Agent loop (conceptual)

```
observe -> think -> act (tool) -> observe -> ...
```

LM chooses **actions** in an environment via structured outputs.

## ReAct-style reasoning

Interleave **reasoning text** with **actions** for interpretability (tradeoff: verbosity, exposure of chain-of-thought).

## Planning

Decompose tasks into steps; dependency on reliable tool state and error handling.

```python
# Non-executable pseudocode for clarity
state = env.reset()
for step in range(max_steps):
    plan = llm.propose_action(state)
    state, reward, done = env.step(plan)
    if done:
        break
```

## Evaluation

Success rate, cost (tokens/latency), safety violations, recovery from tool errors.

---

## Conceptual questions

1. Why do agents often fail in **long horizons** without explicit memory design?
2. What is **tool error propagation**?
3. Compare **open-loop** plans vs closed-loop replanning.
4. When should an agent **ask for clarification** vs act?

---

**Navigate:** [Home](../README.md) · **Previous:** [RAG & tools](02-rag-and-tools.md) · **Next:** [Evaluating LLMs](../evaluation/01-evaluating-llms.md)
