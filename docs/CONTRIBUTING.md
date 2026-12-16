# Development workflow and TensorTonic compatibility

## Protected platform-managed content
- Preserve the existing `study-plans/` tree and any additional TensorTonic-created paths. Never move solutions into a different folder as part of a reorganization.
- The root `README.md` contains `<!-- tensortonic:start -->` and `<!-- tensortonic:end -->`. **Keep both markers exactly once** and do not manually edit the content between them. The platform may update that block after a new solution.
- Our integrated code lives separately in `src/`; editing an exercise in `study-plans/` is not a prerequisite for integration.
- TensorTonic's exact synchronization contract is not verified. After the next submitted exercise, inspect the resulting commit to confirm custom README content and new project files survived.
- If platform sync overwrites the whole README, restore the project overview and consider moving the long-form overview to `docs/` while keeping platform-owned content isolated.

## Local work
```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Quality gates
1. Prefer small, reviewable commits on a feature branch.
2. Each manual implementation should include shape/domain assumptions, reference examples, and edge-case tests.
3. Use numerical gradient checks where meaningful, but do not treat numerical derivatives as exact.
4. Record measured results with seeds, configurations, hardware, and code revision for performance claims.
5. Avoid tracking datasets, model checkpoints, or secrets in Git. Use reproducible download instructions and checksums where possible.
6. Mark roadmap items complete only after independent test evidence.

## Learning principle
Work through TensorTonic exercises independently. Reuse ideas, but write our own integrated APIs and tests. An exercise passing on the platform is distinct from correctness of a reusable implementation.

## Collaboration
Do not modify `study-plans/` or the managed README block in project PRs. Project branches should target `src/`, `tests/`, `experiments/`, `docs/`, and root developer tooling. If a sync occurs while a PR is open, merge/rebase only after checking for conflicts.
