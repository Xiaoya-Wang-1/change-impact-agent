"""Checks every hand-written test case is valid. Runs in CI on every push."""

from pathlib import Path

import pytest

from cia.models import Category, TestCase

TESTSET = Path(__file__).parent.parent / "eval" / "testset"
FILES = sorted(p for p in TESTSET.glob("*.yaml") if not p.name.startswith("_"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_case_is_valid(path: Path) -> None:
    case = TestCase.from_yaml(path)
    assert case.id == path.stem, "id must match the file name"
    assert case.migration.strip(), "migration is empty"
    assert isinstance(case.category, Category)


def test_ids_are_unique() -> None:
    ids = [TestCase.from_yaml(p).id for p in FILES]
    assert len(ids) == len(set(ids))
