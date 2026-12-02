"""Shared data contract between all modules.

Everyone imports from here. Change these only after telling the team,
because lineage, shadow testing, the agent, ML and scoring all depend on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import yaml


class Category(str, Enum):
    """The four impact categories (section 10 of the overview)."""

    HARD_BREAK = "hard_break"  # errors right away
    SILENT_CHANGE = "silent_change"  # no error, but data/results become wrong
    LOCK_RISK = "lock_risk"  # table freezes or slows down
    SAFE = "safe"  # connected, but nothing actually breaks

    @property
    def severity(self) -> int:
        """Higher = worse. Used to pick the overall category of a change."""
        return {"safe": 0, "lock_risk": 1, "silent_change": 2, "hard_break": 3}[self.value]


@dataclass
class TestCase:
    """One hand-written change with its known correct answer (eval/testset/*.yaml)."""

    __test__ = False  # stop pytest from trying to collect this class

    id: str
    database: str
    migration: str
    category: Category
    affected: list[str] = field(default_factory=list)
    author: str = ""
    notes: str = ""
    verified: bool = False  # true once someone ran it on the shadow DB and confirmed

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TestCase":
        raw = yaml.safe_load(Path(path).read_text())
        expected = raw.get("expected") or {}
        return cls(
            id=raw["id"],
            database=raw.get("database", "pagila"),
            migration=raw["migration"],
            category=Category(expected["category"]),
            affected=list(expected.get("affected") or []),
            author=raw.get("author", ""),
            notes=raw.get("notes", ""),
            verified=bool(raw.get("verified", False)),
        )


def load_testset(directory: str | Path = "eval/testset") -> list[TestCase]:
    files = sorted(p for p in Path(directory).glob("*.yaml") if not p.name.startswith("_"))
    return [TestCase.from_yaml(p) for p in files]


@dataclass
class Finding:
    """One affected object and what happens to it."""

    object_name: str  # e.g. "public.customer_list"
    category: Category
    evidence: str = ""  # error message, diff summary, lock timing, ...
    source: str = ""  # which component produced it: lineage | shadow | agent | ml | rules


@dataclass
class ImpactReport:
    """What every approach (baselines and the full agent) returns for one change.

    The scorer only needs `category` and `findings`; the rest is for the report.
    """

    change_id: str
    approach: str  # chatbot | lineage_only | rules_only | ml_only | full_agent
    category: Category
    findings: list[Finding] = field(default_factory=list)
    risk_score: float = 0.0  # 0-100
    explanation: str = ""
    safer_plan: str = ""
    # Optional, filled by the full agent; baselines can leave them empty.
    migration: str = ""  # the SQL that was analyzed
    ml_prediction: dict | None = None  # {"actual": {...}, "production": {...}} from cia.ml.predict()
    plan_verified: bool | None = None  # True/False = safer plan passed/failed on a shadow copy; None = not tested
    checked: list[str] = field(default_factory=list)  # views/queries compared in the shadow test
    limitations: list[str] = field(default_factory=list)

    @property
    def affected(self) -> list[str]:
        return [f.object_name for f in self.findings if f.category != Category.SAFE]
