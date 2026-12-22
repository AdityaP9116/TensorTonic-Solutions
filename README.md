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
# Aditya Patra's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/adityapatra9116.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description | Link |
|---|---|---|
| Estimate a Scalar Derivative | Estimate a scalar polynomial derivative with a forward finite difference using coefficients ordered by ascending power. | https://www.tensortonic.com/problems/autograd-l01-finite-difference-derivative |
| Check a Product-Chain Gradient | Compare analytic gradients with forward-difference estimates for a two-operation scalar graph. | https://www.tensortonic.com/problems/autograd-l01-gradient-check-product-chain |
| Apply a Gradient-Descent Step | Apply one NumPy gradient-descent update and compute the first-order predicted objective change without mutating inputs. | https://www.tensortonic.com/problems/autograd-l01-gradient-descent-step |
| Measure Scalar Expression Partials | Estimate the three partial derivatives of a scalar expression by perturbing one input at a time. | https://www.tensortonic.com/problems/autograd-l01-scalar-expression-partials |
| Build a Scalar Expression Graph | Build a scalar expression graph in forward order from leaf records and addition or multiplication operations. | https://www.tensortonic.com/problems/autograd-l02-build-expression-graph |
| Trace a Reachable Expression Graph | Trace the ordered nodes and parent-to-child edges that contribute to one output in a scalar computation graph. | https://www.tensortonic.com/problems/autograd-l02-trace-reachable-graph |
| Create an Addition Value Node | Create a scalar addition node that stores its forward value, operation type, and ordered parent identifiers. | https://www.tensortonic.com/problems/autograd-l02-value-addition-node |
| Create a Multiplication Value Node | Create a scalar multiplication node that stores its forward value, operation type, and ordered parent identifiers. | https://www.tensortonic.com/problems/autograd-l02-value-multiplication-node |
| Backpropagate Through a Scalar Neuron | Evaluate one tanh neuron and manually propagate an upstream gradient to its inputs, weights, and bias. | https://www.tensortonic.com/problems/autograd-l04-neuron-backward |
| Evaluate a Scalar Neuron | Evaluate a scalar PyTorch tanh neuron from aligned inputs, weights, and bias using promoted floating-point types. | https://www.tensortonic.com/problems/autograd-l04-neuron-forward |
| Gradient-Check a Scalar Neuron | Check a tanh neuron's analytic parameter gradients against one-parameter-at-a-time forward differences in float64. | https://www.tensortonic.com/problems/autograd-l04-neuron-gradient-check |
| Differentiate a Tanh Activation | Evaluate scalar tanh and manually combine its local derivative with an upstream gradient. | https://www.tensortonic.com/problems/autograd-l04-tanh-forward-backward |
| GELU | Implement exact GELU activation in CUDA with one thread per element and the device error-function intrinsic. | https://www.tensortonic.com/problems/cuda-gelu |
| Leaky ReLU | Implement Leaky ReLU activation in CUDA with one thread per element, bounds checks, and a configurable negative slope. | https://www.tensortonic.com/problems/cuda-leaky-relu |
| Implement Dot Product | Implement the dot product of equal-length numeric vectors by summing element-wise products without library shortcuts. | https://www.tensortonic.com/problems/dot-product |
| ReLU | Implement ReLU activation in CUDA with one thread per element, bounds checks, and branch-efficient rectification. | https://www.tensortonic.com/problems/relu |
| Sigmoid | Implement sigmoid activation in CUDA with one thread per element, device exponential math, and bounds-checked memory access. | https://www.tensortonic.com/problems/sigmoid |
| Implement Sigmoid in NumPy | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. | https://www.tensortonic.com/problems/sigmoid-numpy |
| Softmax | Implement numerically stable CUDA softmax over a vector using global maximum and normalization reductions. | https://www.tensortonic.com/problems/softmax |
| Swish | Implement fused Swish or SiLU activation in CUDA with one thread per element and device exponential math. | https://www.tensortonic.com/problems/swish |
| Tanh | Implement hyperbolic tangent activation in CUDA with one thread per element, device intrinsic math, and bounds checks. | https://www.tensortonic.com/problems/tanh |
| Vector Addition | Implement bounds-checked pointwise vector addition in CUDA with one thread per output element. | https://www.tensortonic.com/problems/vector-addition |
| Vector Subtraction | Implement bounds-checked pointwise vector subtraction in CUDA with one thread per output element. | https://www.tensortonic.com/problems/vector-subtract |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/adityapatra9116)
<!-- tensortonic:end -->
