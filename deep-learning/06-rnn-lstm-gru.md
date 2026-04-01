# RNNs, LSTM, and GRU

**Navigate:** [Home](../README.md) · **Previous:** [CNNs](05-convolutional-networks.md) · **Next:** [Tokenization](../nlp/01-tokenization-and-representation.md)

---

## Recurrent update

Hidden state carries summary of past:

\[
h_t = \tanh(W_x x_t + W_h h_{t-1} + b)
\]

**Vanishing gradients** limit learning long-range dependencies in plain RNNs.

## LSTM / GRU

Gated architectures with **forget / input / output** (LSTM) or **update / reset** (GRU) gates regulate information flow.

```python
import torch.nn as nn

lstm = nn.LSTM(input_size=128, hidden_size=256, batch_first=True)
x = torch.randn(8, 20, 128)  # batch, time, feat
out, (h_n, c_n) = lstm(x)
```

## vs Transformers

RNNs process sequentially \(O(T)\) steps deeply coupled; Transformers attend over full context in parallel during training—different scaling story.

---

## Conceptual questions

1. Why is backprop through time expensive in memory?
2. What problem do **gates** solve compared to vanilla tang-RNN cells?
3. Give one advantage of RNNs (or linear attention variants) vs full quadratic self-attention in **inference** on very long streams.
4. Why did LSTM-based seq2seq lose share to Transformers for MT and LM?

---

**Navigate:** [Home](../README.md) · **Previous:** [CNNs](05-convolutional-networks.md) · **Next:** [Tokenization](../nlp/01-tokenization-and-representation.md)
