# From First Principles to a Small LLM

**A hands-on AI/ML engineering journey: calculus → automatic differentiation → neural networks → language modeling → transformers → efficient inference.**

This repository is both my **automatically synchronized TensorTonic solutions archive** and the home for an independently engineered, tested small GPT-style language model. My goal is to understand—not merely call—the mathematics, training algorithms, software systems, and hardware execution underlying modern deep learning.

> **Status (December 2026):** Early foundations. The first finite-difference exercise is synchronized; the autograd engine, MLP, transformer, and LLM are **planned, not yet implemented**. The TensorTonic profile section below may include exercises from other tracks; it is not the same as capstone completion.

## Two complementary tracks

| Track | Where | Ownership |
| --- | --- | --- |
| **TensorTonic exercises** | `study-plans/` (and any additional folders created by TensorTonic) | **Platform-managed:** retain original paths and content so synchronization keeps working. |
| **Integrated LLM project** | `src/first_principles_llm/`, `tests/`, `experiments/`, `docs/` | **Manually maintained:** reusable code, independent verification, training and inference experiments. |

**Compatibility contract:** Do not rename, move, or edit auto-synced exercise paths. The section between `<!-- tensortonic:start -->` and `<!-- tensortonic:end -->` is managed by TensorTonic and should not be edited manually. Future sync behavior should be checked after the next solved exercise. This design avoids relying on an unverified automatic integration between exercise files and our model code.

## Build roadmap

| Milestone | Deliverable | Current status |
| --- | --- | --- |
| 0. Mathematical foundations | Finite differences, partial derivatives, chain rule, gradient checks | **In progress** |
| 1. Micrograd | Scalar computational graph, reverse-mode autodiff, gradient accumulation | Planned |
| 2. Neural network | Dense layers, nonlinearities, loss, gradient descent, trainable MLP | Planned |
| 3. Language models | Bigram baseline, embeddings, neural next-token prediction | Planned |
| 4. Transformer | Tokenizer, attention, residuals, normalization, decoder-only GPT | Planned |
| 5. Training and evaluation | Reproducible datasets, train/validation split, checkpoints, sampling | Planned |
| 6. Efficient inference | KV cache, quantization, batching, latency and memory benchmarks | Planned |
| 7. ML systems extensions | Kernel optimization and inference engine case studies | Future |

The scalar autograd engine is a learning system, **not** the intended backend for full LLM training. Later stages will use tensor-based operations while retaining explicit reference implementations and mathematical tests.

## Repository layout

```text
.
├── README.md                       # Vision and progress; managed TensorTonic block below
├── study-plans/                    # Existing TensorTonic-managed solution paths: do not relocate
├── src/first_principles_llm/       # Independent, integrated implementations
├── tests/                          # Unit tests and numerical gradient checks
├── experiments/                    # Training runs, evaluations, benchmarks
├── docs/
│   ├── ROADMAP.md                  # Measurable milestones and acceptance criteria
│   └── CONTRIBUTING.md             # Sync and development workflow
└── .github/workflows/ci.yml        # Lightweight checks for manually maintained code
```

Some directories are added as milestones begin; their presence does not imply implementation is complete.

## Learning-to-engineering workflow

1. Study the concept using [Karpathy's Zero to Hero](https://karpathy.ai/zero-to-hero.html) and supporting mathematical material.
2. Solve the matching [TensorTonic](https://www.tensortonic.com/study-plans/autograd-from-scratch) exercise independently.
3. Let TensorTonic synchronize the original exercise into `study-plans/`. **Do not overwrite this source of record.**
4. When appropriate, independently reimplement or refactor the concept into `src/` with a clear API and reusable tests.
5. Validate against hand-derived examples, finite differences, and trusted libraries where appropriate. Track actual results, not only attempted exercises.
6. Commit tested changes to the project track, and update milestone documentation.

## Quick start

Python 3.11+ is recommended for the standalone project track.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The project track currently contains scaffolding and smoke tests, not a trained model. The TensorTonic exercise archive can be browsed independently.

## Learning resources

- [TensorTonic: Build Micrograd From Scratch](https://www.tensortonic.com/study-plans/autograd-from-scratch)
- [TensorTonic: Language Modeling From Scratch](https://www.tensortonic.com/study-plans/language-modeling-from-scratch)
- [Karpathy: Neural Networks — Zero to Hero](https://karpathy.ai/zero-to-hero.html)
- [Karpathy: micrograd](https://github.com/karpathy/micrograd)
- [Karpathy: makemore](https://github.com/karpathy/makemore)
- [Dive into Deep Learning](https://d2l.ai/)

## TensorTonic verified solutions

The following section is **platform-managed** and intentionally preserved. These solved problems cover several learning tracks and are not all LLM milestones.

<!-- tensortonic:start -->
# Aditya Patra's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/adityapatra9116.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description | Link |
|---|---|---|
| Estimate a Scalar Derivative | Estimate a scalar polynomial derivative with a forward finite difference using coefficients ordered by ascending power. | https://www.tensortonic.com/problems/autograd-l01-finite-difference-derivative |
| Measure Scalar Expression Partials | Estimate the three partial derivatives of a scalar expression by perturbing one input at a time. | https://www.tensortonic.com/problems/autograd-l01-scalar-expression-partials |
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
