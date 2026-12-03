"""Command-line entry point:  uv run cia <command>"""

from __future__ import annotations

import argparse
import sys

from cia.models import load_testset


def cmd_check(_: argparse.Namespace) -> int:
    """Confirm the database is up and Pagila is loaded."""
    from cia.db import connect

    with connect() as conn:
        version = conn.execute("SHOW server_version").fetchone()[0]
        tables = conn.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
        ).fetchone()[0]
        views = [r[0] for r in conn.execute(
            "SELECT viewname FROM pg_views WHERE schemaname = 'public' ORDER BY 1"
        )]
        big = conn.execute("SELECT to_regclass('public.rental_big') IS NOT NULL").fetchone()[0]
    print(f"Postgres {version}: {tables} tables, {len(views)} views")
    print("views:", ", ".join(views))
    print("rental_big:", "present" if big else "missing (run `make bigtable`)")
    return 0


def cmd_testset(args: argparse.Namespace) -> int:
    """Validate and summarize the hand-written test set."""
    cases = load_testset(args.dir)
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.category.value] = counts.get(c.category.value, 0) + 1
    print(f"{len(cases)} test cases ({sum(c.verified for c in cases)} verified)")
    for cat, n in sorted(counts.items()):
        print(f"  {cat:14} {n}")
    return 0


def cmd_lineage(args: argparse.Namespace) -> int:
    """Dependency map: summary, downstream of objects/migrations, Mermaid, pg_depend check."""
    from pathlib import Path

    from cia.db import connect
    from cia.lineage import LineageGraph, changed_objects, to_mermaid
    from cia.lineage.sources import catalog_dependencies

    with connect() as conn:
        graph = LineageGraph.from_database(conn, queries_dir=args.queries)
        pg_edges = catalog_dependencies(conn) if args.check else set()

    for name, err in graph.parse_errors.items():
        print(f"parse error in {name}: {err}", file=sys.stderr)

    if args.check:
        ours = {(c, v) for c, v in graph.edges() if graph.g.nodes[v]["kind"] == "view"}
        missing, extra = sorted(pg_edges - ours), sorted(ours - pg_edges)
        print(f"pg_depend: {len(pg_edges)} column->view edges, sqlglot: {len(ours)}")
        for c, v in missing:
            print(f"  missing  {c} -> {v}")
        for c, v in extra:
            print(f"  extra    {c} -> {v}")
        print("match" if not (missing or extra) else f"{len(missing)} missing, {len(extra)} extra")
        return 0 if not (missing or extra) else 1

    targets = list(args.objects)
    if args.migration:
        sql = Path(args.migration).read_text()
        for ch in changed_objects(sql):
            print(f"change: {ch.action} on {ch.target}")
            targets.append(ch.target)

    if not targets:
        print(
            f"{len(graph.objects('table'))} tables, {len(graph.objects('view'))} views, "
            f"{len(graph.objects('query'))} queries, {len(graph.edges())} column->object edges"
        )
        if args.mermaid:
            from cia.lineage.diagram import overview_mermaid

            print("\n" + overview_mermaid(graph))
        return _write_lineage_files(args, graph, [])  # overview

    known = []
    for target in targets:
        try:
            impacts = graph.downstream(target)
        except KeyError as e:
            print(e.args[0])
            continue
        known.append(target)
        print(f"\n{graph.resolve(target)}: {len(impacts)} affected  {graph.features(target)}")
        for i in impacts:
            print(f"  depth {i.depth}  {i.kind:5}  {i.name}")
    if args.mermaid and known:
        print("\n" + to_mermaid(graph, known))
    return _write_lineage_files(args, graph, known) if known else 1


def _write_lineage_files(args: argparse.Namespace, graph, targets: list[str]) -> int:
    """--md: impact report for `targets`, or the whole-database overview if empty."""
    from pathlib import Path

    from cia.lineage import export

    if args.md:
        doc = export.impact_markdown(graph, targets) if targets else export.overview_markdown(graph)
        path = Path(args.md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc)
        print(f"wrote {path}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """Render a lineage-only report for an evaluation case."""
    from pathlib import Path

    from cia.baselines import lineage_only
    from cia.db import connect
    from cia.lineage import LineageGraph, changed_objects
    from cia.models import TestCase
    from cia.report import render_markdown

    case = TestCase.from_yaml(args.case)
    targets = [change.target for change in changed_objects(case.migration)]
    if not targets:
        print("No supported change targets found in the migration.", file=sys.stderr)
        return 1

    with connect(case.database) as conn:
        graph = LineageGraph.from_database(conn, queries_dir=args.queries)

    for name, error in graph.parse_errors.items():
        print(f"parse error in {name}: {error}", file=sys.stderr)

    report = lineage_only.run(case, graph)
    report.safer_plan = args.safer_plan or ""
    markdown = render_markdown(report, graph, targets)
    if args.md:
        path = Path(args.md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
        print(f"wrote {path}")
    else:
        print(markdown, end="")
    return 0


def cmd_shadow(args: argparse.Namespace) -> int:
    """Run test cases (or a .sql file) on a shadow copy and compare with the expected answer."""
    from pathlib import Path

    import psycopg

    from cia.models import TestCase
    from cia.shadow import ShadowError, run_shadow_test, shadow_db

    if args.all:
        items = [(c.id, c.migration, c.category) for c in load_testset(args.dir)]
    elif args.path and args.path.endswith((".yaml", ".yml")):
        c = TestCase.from_yaml(args.path)
        items = [(c.id, c.migration, c.category)]
    elif args.path:
        items = [(Path(args.path).name, Path(args.path).read_text(), None)]
    else:
        print("give a test case / .sql file, or --all", file=sys.stderr)
        return 2

    def run_all(dbname):
        return [(cid, exp, run_shadow_test(mig, dbname=dbname, queries_dir=args.queries, lock_ms=args.lock_ms))
                for cid, mig, exp in items]

    try:
        if args.no_copy:
            results = run_all(None)
        else:
            print("creating shadow copy of pagila ...", file=sys.stderr)
            with shadow_db("pagila") as name:
                results = run_all(name)
    except psycopg.errors.ObjectInUse:
        print("Can't copy pagila while something else is connected to it (close `make psql`), "
              "or run with --no-copy.", file=sys.stderr)
        return 1
    except ShadowError as e:
        print(e, file=sys.stderr)
        return 1

    if len(results) == 1:
        cid, exp, r = results[0]
        print(f"{cid}: {r.category.value}" + (f"  (expected {exp.value})" if exp else ""))
        print(f"migration: {'ok' if r.migration_ok else 'FAILED: ' + r.error}  ({r.duration_ms:.0f} ms)")
        print("blocking locks:", ", ".join(f"{t} {m}" for t, m in r.blocking_locks.items()) or "none")
        print(f"compared {len(r.checked)} dependents")
        for f in r.findings:
            print(f"  {f.category.value:14} {f.object_name}: {f.evidence}")
        return 0

    print(f"{'case':16} {'expected':14} {'shadow':14} {'match':6} {'ms':>7}  blocking locks")
    matches = 0
    for cid, exp, r in results:
        ok = exp is None or exp == r.category
        matches += ok
        locks = ", ".join(f"{t.removeprefix('public.')} {m}" for t, m in r.blocking_locks.items())
        print(f"{cid:16} {(exp.value if exp else '-'):14} {r.category.value:14} "
              f"{'yes' if ok else 'NO':6} {r.duration_ms:7.0f}  {locks}")
    print(f"\n{matches}/{len(results)} match the expected category")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Auto-generate many changes, run each on a shadow copy, write training data for the ML model."""
    import psycopg

    from cia.shadow.generate import generate

    try:
        generate(
            out=args.out, limit=args.limit, seed=args.seed, skip_big=args.skip_big,
            use_copy=not args.no_copy, queries_dir=args.queries, lock_ms=args.lock_ms,
            dry_run=args.dry_run,
        )
    except psycopg.errors.ObjectInUse:
        print("Can't copy pagila while something else is connected to it (close `make psql`), "
              "or run with --no-copy.", file=sys.stderr)
        return 1
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Fit the risk model from a CSV of shadow outcomes."""
    from cia.ml import train

    try:
        result = train(args.input, args.out, args.testset)
    except (OSError, ValueError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1
    print(f"Trained on {result['training_rows']} of {result['input_rows']} rows. "
          f"Excluded {len(result['overlapping_rows'])} test-set overlaps and "
          f"{result['invalid_shadow_runs']} failed shadow runs.")
    for label, count in result["label_counts"].items():
        print(f"  {label:14} {count}")
    print(f"wrote {args.out}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Full agent: fixed tool pipeline + one LLM call -> impact report (Markdown)."""
    from pathlib import Path

    import psycopg

    from cia.agent import analyze
    from cia.agent.cache import LLMCache
    from cia.agent.llm import FakeLLM, LLMError, from_env
    from cia.models import TestCase
    from cia.report import render_markdown
    from cia.shadow import shadow_db

    if args.all:
        items = [(c.id, c.migration, c.category) for c in load_testset(args.dir)]
    elif args.path and args.path.endswith((".yaml", ".yml")):
        c = TestCase.from_yaml(args.path)
        items = [(c.id, c.migration, c.category)]
    elif args.path:
        items = [(Path(args.path).stem, Path(args.path).read_text(), None)]
    else:
        print("give a test case / .sql file, or --all", file=sys.stderr)
        return 2

    try:
        llm = FakeLLM() if args.fake else from_env()
    except LLMError as e:
        print(f"LLM not configured: {e}", file=sys.stderr)
        return 2
    cache = LLMCache(enabled=not (args.no_cache or args.fake))
    results_dir = None if args.fake else "data/results"  # fake runs never reach the scorer

    def run(shadow_name: str | None) -> list:
        out, quota_hit = [], False
        for cid, mig, expected in items:
            r = analyze(mig, cid, llm, shadow_dbname=shadow_name, queries_dir=args.queries,
                        lock_ms=args.lock_ms, cache=cache, results_dir=results_dir, skip_llm=quota_hit)
            quota_hit = quota_hit or r.error_kind == "quota_exhausted"
            out.append((r, expected))
            if args.all:
                print(f"{cid:16} {r.status:10} {(r.report.category.value if r.report else '-'):14} "
                      f"llm_calls={r.llm_calls}", file=sys.stderr)
        return out

    try:
        if len(items) > 1:
            print("creating shadow copy of pagila ...", file=sys.stderr)
            with shadow_db("pagila") as name:
                results = run(name)
        else:
            results = run(None)
    except psycopg.errors.ObjectInUse:
        print("Can't copy pagila while something else is connected to it (close `make psql`).",
              file=sys.stderr)
        return 1
    except psycopg.OperationalError as e:
        print(f"Database not reachable (is Docker running? `make up`): {str(e).splitlines()[0]}",
              file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    for r, expected in results:
        if r.report is None:
            print(f"{r.case_id}: {r.status}: {r.error}", file=sys.stderr)
            continue
        markdown = render_markdown(r.report, r.graph, r.targets) if r.graph else ""
        if r.status != "ok":
            markdown = f"> **Status: {r.status}** ({r.error_kind}): {r.error}\n\n" + markdown
        if args.md and len(results) == 1:
            path = Path(args.md)
        elif args.all:
            path = out_dir / f"{r.case_id}.md"
        else:
            path = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(markdown, encoding="utf-8")
            print(f"wrote {path}", file=sys.stderr)
        else:
            print(markdown, end="")
        match = "" if expected is None else f"  (expected {expected.value})"
        plan = {True: "passed", False: "failed", None: "-"}[r.report.plan_verified]
        if r.plan_checks:
            plan += f" ({len(r.plan_checks)} attempt(s))"
        print(f"{r.case_id}: {r.status}, {r.report.category.value}, risk {r.report.risk_score:g}, "
              f"plan {plan}, {r.llm_calls} LLM call(s), {r.duration_ms / 1000:.1f}s{match}  log: {r.log_path}",
              file=sys.stderr)
    return 0 if all(r.status == "ok" for r, _ in results) else 1


def cmd_runs(args: argparse.Namespace) -> int:
    """Statistics from the agent's run logs (data/runs/)."""
    from cia.agent import runstats

    every = runstats.load_runs(args.dir, day=args.day, include_fake=args.include_fake)
    runs = every if args.all_runs else runstats.latest_per_case(every)

    if args.case:
        matches = [r for r in every if r.case == args.case]
        if not matches:
            print(f"No runs of {args.case} in {args.dir}.", file=sys.stderr)
            return 1
        print(runstats.format_timeline(matches[-1], messages=args.messages))
        if len(matches) > 1:
            print(f"\n({len(matches)} runs of this case; this is the latest)")
        return 0
    if args.failed:
        print(runstats.format_failed(runs))
        return 0
    try:
        expected = {c.id: c.category.value for c in load_testset(args.testset)}
    except Exception:  # noqa: BLE001 - the sanity check is optional
        expected = {}
    print(runstats.format_overview(runs, every, expected, root=args.dir, latest_only=not args.all_runs))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cia", description="Change Impact Agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="check the database connection").set_defaults(func=cmd_check)

    p = sub.add_parser("testset", help="validate the test set")
    p.add_argument("--dir", default="eval/testset")
    p.set_defaults(func=cmd_testset)

    p = sub.add_parser("lineage", help="dependency map: what depends on a table/column")
    p.add_argument("objects", nargs="*", help="e.g. address.phone or customer")
    p.add_argument("--migration", help="SQL file; analyze the objects it changes")
    p.add_argument("--mermaid", action="store_true", help="also print a Mermaid diagram")
    p.add_argument("--md", metavar="PATH", help="write a Markdown report (whole-database overview if no objects given)")
    p.add_argument("--check", action="store_true", help="compare with Postgres's pg_depend")
    p.add_argument("--queries", default="queries", help="folder of project SQL files")
    p.set_defaults(func=cmd_lineage)

    p = sub.add_parser("baseline", help="render a lineage-only report from an evaluation case")
    p.add_argument("case", help="evaluation YAML file")
    p.add_argument("--queries", default="queries", help="folder of project SQL files")
    p.add_argument("--safer-plan", help="reviewed migration plan to include in the report")
    p.add_argument("--md", metavar="PATH", help="write the report to a Markdown file")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("shadow", help="run test cases on a shadow copy and see what really happens")
    p.add_argument("path", nargs="?", help="test case YAML or .sql migration file")
    p.add_argument("--all", action="store_true", help="run every case in --dir and compare")
    p.add_argument("--dir", default="eval/testset")
    p.add_argument("--queries", default="queries", help="folder of project SQL files")
    p.add_argument("--lock-ms", type=float, default=100.0, help="blocking lock this long = lock_risk")
    p.add_argument("--no-copy", action="store_true", help="skip the copy (still rolled back)")
    p.set_defaults(func=cmd_shadow)

    p = sub.add_parser("generate", help="auto-generate changes and record shadow outcomes (training data)")
    p.add_argument("--out", default="data/training.csv")
    p.add_argument("--limit", type=int, help="test only a random sample of this many changes")
    p.add_argument("--seed", type=int, default=0, help="random seed for --limit")
    p.add_argument("--skip-big", action="store_true", help="leave out rental_big (much faster)")
    p.add_argument("--dry-run", action="store_true", help="only list how many changes would run")
    p.add_argument("--queries", default="queries", help="folder of project SQL files")
    p.add_argument("--lock-ms", type=float, default=100.0, help="blocking lock this long = lock_risk")
    p.add_argument("--no-copy", action="store_true", help="skip the copy (still rolled back)")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="fit the ML risk model from generated data")
    p.add_argument("--input", default="data/training.csv")
    p.add_argument("--out", default="data/model.joblib")
    p.add_argument("--testset", default="eval/testset", help="held-out YAML cases to exclude from training")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("analyze", help="full agent: analyze a migration and write the impact report")
    p.add_argument("path", nargs="?", help="test case YAML or .sql migration file")
    p.add_argument("--all", action="store_true", help="analyze every case in --dir")
    p.add_argument("--dir", default="eval/testset")
    p.add_argument("--md", metavar="PATH", help="write the report here (single case)")
    p.add_argument("--out-dir", default="outputs/agent", help="where --all writes one report per case")
    p.add_argument("--queries", default="queries", help="folder of project SQL files")
    p.add_argument("--lock-ms", type=float, default=100.0, help="blocking lock this long = lock_risk")
    p.add_argument("--no-cache", action="store_true", help="don't read or write data/llm_cache")
    p.add_argument("--fake", action="store_true", help="offline: scripted LLM, no key, nothing saved to results")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("runs", help="statistics from the agent's run logs (data/runs/)")
    p.add_argument("case", nargs="?", help="show the timeline of this case's latest run")
    p.add_argument("--failed", action="store_true", help="only cases that failed, and plans that failed")
    p.add_argument("--all-runs", action="store_true", help="count every run, not just the latest per case")
    p.add_argument("--day", metavar="YYYY-MM-DD", help="only runs from this day")
    p.add_argument("--include-fake", action="store_true", help="also count runs with the fake AI")
    p.add_argument("--messages", action="store_true", help="with a case: also print what was sent to the AI")
    p.add_argument("--dir", default="data/runs", help="where the run logs are")
    p.add_argument("--testset", default="eval/testset", help="for the expected-answer sanity check")
    p.set_defaults(func=cmd_runs)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
