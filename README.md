# FirstPrinciples LLM

**An experimental language modeling stack, from automatic differentiation to transformer training and efficient inference.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20development-blue)

## Overview

FirstPrinciples LLM is an independent engineering project investigating the full computational pipeline behind decoder-only language models. The objective is to build a small GPT-style model with explicit implementations of its core algorithms, reproducible training experiments, and measurable inference performance.

The project progresses from scalar reverse-mode automatic differentiation to tensor-based neural networks and transformer architectures, with an emphasis on numerical correctness, modular design, and hardware-aware optimization.

**Development status:** Foundation stage. Repository scaffolding and package smoke tests are established; numerical differentiation exercises are present. The integrated autograd engine, model training pipeline, and inference runtime are planned.

## Target architecture

```text
Text → Tokenizer → Token embeddings → Decoder blocks → Logits → Sampling
                                        │
                           Causal multi-head attention
                           Feed-forward network
                           Residual connections + normalization

Training: dataset → forward pass → loss → gradients → optimizer
Inference: checkpoint → prefill → autoregressive decoding → KV cache
```

The scalar differentiation engine serves as a reference for gradient mechanics. Transformer training will use tensor-based computation rather than scalar graph execution.

## Engineering roadmap

| Subsystem | Scope | Status |
| --- | --- | --- |
| Numerical foundations | Finite differences, partial derivatives, gradient checks | In progress |
| Autograd | Computational DAG, reverse-mode differentiation, gradient accumulation | Planned |
| Neural networks | Dense layers, activations, loss functions, optimization | Planned |
| Language modeling | Bigram baseline, embeddings, tokenization | Planned |
| Transformer | Causal attention, decoder blocks, GPT-style architecture | Planned |
| Training | Dataset pipeline, checkpoints, reproducible evaluation | Planned |
| Inference | Autoregressive generation, KV caching, quantization | Planned |
| Performance | CPU/GPU benchmarks, custom kernels, memory optimization | Planned |

Detailed milestones and acceptance criteria: [Engineering roadmap](docs/ROADMAP.md).

## Repository structure

```text
src/first_principles_llm/   # Integrated model and systems implementations
tests/                     # Correctness and regression tests
experiments/               # Reproducible training and performance studies
docs/                      # Architecture, milestones, development workflow
study-plans/               # Foundational practice and reference exercises
.github/workflows/         # Continuous integration
```

## Getting started

Requires Python 3.11 or later.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The current package is a scaffold; model training and generation commands will be documented when implemented.

## Validation and performance

Correctness will be established through analytical reference cases, finite-difference gradient checks, comparison with trusted tensor implementations, causality tests, and reproducible training runs. Inference experiments will report latency, tokens per second, memory footprint, and quality trade-offs under documented hardware and workload configurations.

No model quality or performance results are claimed at this stage.

## References

The project draws on Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), [micrograd](https://github.com/karpathy/micrograd), and [makemore](https://github.com/karpathy/makemore). Supporting practice and synchronization details are documented in the [development guide](docs/CONTRIBUTING.md).

---

**Aditya Patra** · Electrical and Computer Engineering, The University of Texas at Austin

<!-- tensortonic:start -->
<!-- tensortonic:end -->
