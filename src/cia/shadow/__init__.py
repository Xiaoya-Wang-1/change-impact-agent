"""Safe-copy testing and training data.  Owner: Sagar Mittal

- shadow_db(): disposable copy of a database (done, see below)
- TODO apply a migration on the copy, run dependent queries before/after, diff results
- TODO measure locks / duration on the big table (see scripts/make_big_table.sql)
- TODO script that auto-generates many changes and records real outcomes -> data/training.csv
"""

from cia.shadow.copy import shadow_db

__all__ = ["shadow_db"]
