# LLM & Machine Learning — Concept Library

This folder is a **Markdown-only** study path from classical machine learning through modern large language models. Each topic file includes intuition, short **code snippets**, and **conceptual questions** (work through answers in the same file or a notebook).

**How to use:** Follow the numbered path below, or jump to any section. Every `.md` file has **Navigation** links at the top and bottom.

---

## Learning path (recommended order)

| Step | Topic | File |
|------|--------|------|
| 1 | Math for ML (vectors, gradients) | [foundations/01-math-for-ml.md](foundations/01-math-for-ml.md) |
| 2 | Probability & information | [foundations/02-probability-information.md](foundations/02-probability-information.md) |
| 3 | Data, features, labels | [foundations/03-data-and-features.md](foundations/03-data-and-features.md) |
| 4 | Supervised learning | [ml-core/01-supervised-learning.md](ml-core/01-supervised-learning.md) |
| 5 | Loss functions & optimization basics | [ml-core/02-loss-and-optimization-basics.md](ml-core/02-loss-and-optimization-basics.md) |
| 6 | Unsupervised learning | [ml-core/03-unsupervised-learning.md](ml-core/03-unsupervised-learning.md) |
| 7 | Metrics & cross-validation | [ml-core/04-metrics-and-validation.md](ml-core/04-metrics-and-validation.md) |
| 8 | Bias–variance & generalization | [ml-core/05-bias-variance-generalization.md](ml-core/05-bias-variance-generalization.md) |
| 9 | Trees, boosting, SVMs (baselines) | [ml-core/06-classical-ensembles.md](ml-core/06-classical-ensembles.md) |
| 10 | Neural networks & forward pass | [deep-learning/01-neural-networks.md](deep-learning/01-neural-networks.md) |
| 11 | Backpropagation & autodiff | [deep-learning/02-backpropagation-autodiff.md](deep-learning/02-backpropagation-autodiff.md) |
| 12 | Activations, normalization, dropout | [deep-learning/03-activations-regularization.md](deep-learning/03-activations-regularization.md) |
| 13 | Optimizers & learning-rate schedules | [deep-learning/04-optimizers-and-schedules.md](deep-learning/04-optimizers-and-schedules.md) |
| 14 | CNNs | [deep-learning/05-convolutional-networks.md](deep-learning/05-convolutional-networks.md) |
| 15 | RNNs, LSTM, GRU | [deep-learning/06-rnn-lstm-gru.md](deep-learning/06-rnn-lstm-gru.md) |
| 16 | Tokenization & text representation | [nlp/01-tokenization-and-representation.md](nlp/01-tokenization-and-representation.md) |
| 17 | Word2Vec, GloVe, fastText | [nlp/02-word-embeddings.md](nlp/02-word-embeddings.md) |
| 18 | Language modeling before Transformers | [nlp/03-ngrams-and-neural-lms.md](nlp/03-ngrams-and-neural-lms.md) |
| 19 | Attention & self-attention | [transformers/01-attention.md](transformers/01-attention.md) |
| 20 | Transformer architecture | [transformers/02-transformer-architecture.md](transformers/02-transformer-architecture.md) |
| 21 | Positional encoding & KV cache | [transformers/03-positional-encoding-kv-cache.md](transformers/03-positional-encoding-kv-cache.md) |
| 22 | Scaling, LLM families | [llms/01-scaling-and-families.md](llms/01-scaling-and-families.md) |
| 23 | Pre-training objectives | [llms/02-pretraining-objectives.md](llms/02-pretraining-objectives.md) |
| 24 | Context length & long context | [llms/03-context-and-long-context.md](llms/03-context-and-long-context.md) |
| 25 | Decoding & sampling | [llms/04-decoding-and-sampling.md](llms/04-decoding-and-sampling.md) |
| 26 | Fine-tuning & instruction data | [training/01-fine-tuning-and-sft.md](training/01-fine-tuning-and-sft.md) |
| 27 | PEFT, LoRA, adapters | [training/02-peft-lora.md](training/02-peft-lora.md) |
| 28 | RLHF, DPO, preference optimization | [training/03-alignment-rlhf-dpo.md](training/03-alignment-rlhf-dpo.md) |
| 29 | Prompt engineering | [applications/01-prompt-engineering.md](applications/01-prompt-engineering.md) |
| 30 | RAG & tool use | [applications/02-rag-and-tools.md](applications/02-rag-and-tools.md) |
| 31 | Agents & planning | [applications/03-agents-and-planning.md](applications/03-agents-and-planning.md) |
| 32 | Evaluating LLMs | [evaluation/01-evaluating-llms.md](evaluation/01-evaluating-llms.md) |
| 33 | Hallucination, safety, alignment risks | [evaluation/02-safety-and-hallucination.md](evaluation/02-safety-and-hallucination.md) |
| 34 | Systems: training, inference, quantization | [systems/01-ml-systems-and-efficiency.md](systems/01-ml-systems-and-efficiency.md) |

---

## Browse by theme

- **Foundations:** [01](foundations/01-math-for-ml.md) · [02](foundations/02-probability-information.md) · [03](foundations/03-data-and-features.md)
- **ML core:** [01](ml-core/01-supervised-learning.md) · [02](ml-core/02-loss-and-optimization-basics.md) · [03](ml-core/03-unsupervised-learning.md) · [04](ml-core/04-metrics-and-validation.md) · [05](ml-core/05-bias-variance-generalization.md) · [06](ml-core/06-classical-ensembles.md)
- **Deep learning:** [01](deep-learning/01-neural-networks.md) · [02](deep-learning/02-backpropagation-autodiff.md) · [03](deep-learning/03-activations-regularization.md) · [04](deep-learning/04-optimizers-and-schedules.md) · [05](deep-learning/05-convolutional-networks.md) · [06](deep-learning/06-rnn-lstm-gru.md)
- **NLP:** [01](nlp/01-tokenization-and-representation.md) · [02](nlp/02-word-embeddings.md) · [03](nlp/03-ngrams-and-neural-lms.md)
- **Transformers:** [01](transformers/01-attention.md) · [02](transformers/02-transformer-architecture.md) · [03](transformers/03-positional-encoding-kv-cache.md)
- **LLMs:** [01](llms/01-scaling-and-families.md) · [02](llms/02-pretraining-objectives.md) · [03](llms/03-context-and-long-context.md) · [04](llms/04-decoding-and-sampling.md)
- **Training / alignment:** [01](training/01-fine-tuning-and-sft.md) · [02](training/02-peft-lora.md) · [03](training/03-alignment-rlhf-dpo.md)
- **Applications:** [01](applications/01-prompt-engineering.md) · [02](applications/02-rag-and-tools.md) · [03](applications/03-agents-and-planning.md)
- **Evaluation:** [01](evaluation/01-evaluating-llms.md) · [02](evaluation/02-safety-and-hallucination.md)
- **Systems:** [01](systems/01-ml-systems-and-efficiency.md)

---

*All materials are reference notes for study; verify details against papers and docs when implementing production systems.*
