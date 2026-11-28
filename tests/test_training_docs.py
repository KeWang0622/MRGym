"""docs/training.md holds no typed band table: what is computed is compared with the code."""
import os

import pytest

from mrgym import learn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")


def _read(*parts):
    path = os.path.join(DOCS, *parts)
    if not os.path.exists(path):
        pytest.skip("the tests are not running from a checkout of the repository")
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_band_table_of_the_training_page_is_the_computed_one():
    doc = _read("training.md")
    start, end = "<!-- band-table: mrgym.learn.band_table() -->", "<!-- /band-table -->"
    assert doc[doc.index(start) + len(start):doc.index(end)].strip() == learn.band_table()
    assert f"at least {100 * learn.MIXED_MIN:.0f} %" in doc and "groups of 8" in doc and learn.GROUP_SIZE == 8
