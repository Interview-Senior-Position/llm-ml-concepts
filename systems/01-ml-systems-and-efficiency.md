# ML systems: training, inference, quantization

**Navigate:** [Home](../README.md) · **Previous:** [Safety & hallucination](../evaluation/02-safety-and-hallucination.md) · **Next:** [Home — course complete](../README.md)

---

## Distributed training

**Data parallel:** split batches across devices; sync gradients.  
**Tensor / pipeline parallel:** split large models across devices.

## Mixed precision (FP16/BF16)

Speed and memory; requires loss scaling / stability care for FP16.

## Inference optimization

KV cache, batching, FlashAttention kernels, speculative decoding.

## Quantization

INT8/INT4 weights/activations reduce memory; **PTQ** (post-training) vs **QAT** (quantization-aware training).

```python
# Conceptual — APIs differ by framework
# torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
```

## Serving

Autoscaling GPU workers, request routing, rate limits, observability (tokens/sec, queue depth).

---

## Conceptual questions

1. Why does **communication** become the bottleneck in large-scale data-parallel training?
2. What breaks when aggressively quantizing without calibration data?
3. Compare **throughput** vs **latency** optimizations in serving chat.
4. Why is **KV cache memory** a limiter for long-context interactive apps?

---

**Navigate:** [Home](../README.md) · **Previous:** [Safety & hallucination](../evaluation/02-safety-and-hallucination.md) · **Next:** [Home — end of path](../README.md)
