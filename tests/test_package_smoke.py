"""Scaffolding-only smoke tests; not evidence of model correctness."""


def test_package_importable():
    import first_principles_llm

    assert first_principles_llm.__version__ == "0.0.0"
