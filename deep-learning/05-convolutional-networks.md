# Convolutional neural networks (CNNs)

**Navigate:** [Home](../README.md) · **Previous:** [Optimizers](04-optimizers-and-schedules.md) · **Next:** [RNN, LSTM, GRU](06-rnn-lstm-gru.md)

---

## Convolution idea

Slide a **kernel** over spatial dimensions; **local connectivity** + **weight sharing** exploit translation structure in images/signals.

```python
import torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)
```

## Pooling

Reduces spatial size; increases receptive field cheaply (though many modern nets use strided convs instead).

## Receptive field

Deeper stacks see larger image regions—analogous (loosely) to context growth in sequence models.

---

## Conceptual questions

1. Why is a CNN more sample-efficient on images than a fully connected net with flattened pixels?
2. What does **channel** mean in `Conv2d`?
3. How does **padding** affect output spatial size?
4. When might 1D convolutions apply to **text** before Transformers dominated?

---

**Navigate:** [Home](../README.md) · **Previous:** [Optimizers](04-optimizers-and-schedules.md) · **Next:** [RNN, LSTM, GRU](06-rnn-lstm-gru.md)
