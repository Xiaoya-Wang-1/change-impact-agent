"""Safe-copy testing and training data.  Owner: Sagar Mittal

- shadow_db(): disposable copy of a database (copy.py)
- run_shadow_test(): apply a migration in a rolled-back transaction, run dependents
  before/after, diff results, record locks and timing -> ShadowResult (runner.py)
- TODO training-data generator: many auto-generated changes -> data/training.csv
"""

from cia.shadow.copy import shadow_db
from cia.shadow.runner import ShadowError, ShadowResult, dependents, run_shadow_test

__all__ = ["ShadowError", "ShadowResult", "dependents", "run_shadow_test", "shadow_db"]
