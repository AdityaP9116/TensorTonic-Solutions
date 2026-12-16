# From-First-Principles LLM Roadmap

## Objective
Build a small, decoder-only language model, independently understanding and testing gradients, training, tokenization, attention, and generation. Treat TensorTonic solutions as learning evidence, not as automatic production modules.

**Progress rules:** `Not started`, `Introduced`, `Practiced`, `Independently verified`. Only the last state means milestone complete. A TensorTonic verified solution demonstrates a passed exercise, not integration into the capstone.

| Phase | Implementation evidence | Verification gate | Status |
|---|---|---|---|
| 0. Calculus | Numerical / partial derivatives and chain rule | Numerical errors characterized, including choice of step size | Practiced: first finite difference synced |
| 1. Autograd | `Value` DAG; operators; reverse topological backward; gradient accumulation | Analytic cases + finite differences + repeated-node DAG checks | Not started |
| 2. MLP | Neurons, layers, nonlinearities, loss, SGD | Train tiny dataset; loss decreases; gradient tests | Not started |
| 3. Language modeling | Bigram baseline; embeddings; neural predictor | Baseline perplexity / NLL; reproducible split and sampling | Not started |
| 4. Decoder-only GPT | Tokenizer; Q/K/V; masks; multihead attention; MLP blocks | Shape, mask, causality, reference tests; tiny training run | Not started |
| 5. Training system | Data loader, optimizer, seeds, checkpoints, validation | Reproduce run from logged config; overfit tiny batch | Not started |
| 6. Inference optimization | KV cache, sampling, quantization experiments | Compare tokens/s, latency, memory, output quality | Not started |
| 7. Systems research | CPU/GPU reference comparisons and kernel case studies | Controlled correctness + performance experiments | Future |

## Milestones
- **v0.1 — Micrograd:** independent scalar autograd engine with documented graph traversal and tests.
- **v0.2 — NN:** end-to-end training of an MLP.
- **v0.3 — Language model:** bigram and neural language model.
- **v0.4 — Attention & transformer:** causal decoder implementation.
- **v1.0 — Small GPT:** train, evaluate, checkpoint, and sample.
- **Later:** quantization, caching, compiler/kernel and inference-engine work.

## Current checkpoint (2026-12-16)
TensorTonic's `autograd-l01-finite-difference-derivative` solution appears under `study-plans/autograd-from-scratch/`. Next: partial derivatives, computational graphs, then `Value` implementation. Do not imply the core `Value` system is implemented yet.

## Independence and architecture
The scalar autograd engine is pedagogical; the GPT training system should transition to tensor-based operations, with reference computations to support correctness. We should preserve raw TensorTonic exports as-is while developing separate, maintainable project modules.

## Session process
Concept → mathematical derivation → TensorTonic independent solution → verify → integrate only where reusable → dedicated tests → log completion evidence.
