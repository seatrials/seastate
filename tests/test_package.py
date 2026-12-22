import re
from pathlib import Path

import seastate


def test_the_two_versions_agree():
    """AGENTS.md: the version is in two places, and an environment only notices a moved pin when it changes."""
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "(.+)"$', text, re.M).group(1) == seastate.__version__


def test_everything_promised_is_there():
    assert all(hasattr(seastate, name) for name in seastate.__all__)
