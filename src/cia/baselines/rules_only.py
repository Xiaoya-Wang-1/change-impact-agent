"""Classify the migration using the same shadow test as the full agent."""

from cia.models import Category, ImpactReport, TestCase
from cia.shadow import ShadowError, run_shadow_test


def run(case: TestCase, shadow_name: str, lock_ms: float) -> ImpactReport:
    result = run_shadow_test(case.migration, dbname=shadow_name, lock_ms=lock_ms)
    if not result.migration_ok and result.category == Category.SAFE:
        raise ShadowError(result.note or result.error)
    return result.to_report(case.id, approach="rules_only")
