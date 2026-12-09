"""Demo UI for the Change Impact Agent (local only).

    make ui        # = uv run --group ui streamlit run app/streamlit_app.py

Runs on http://127.0.0.1:8501 and is reachable only from this computer. It calls the same
pipeline as `cia analyze`. Runs from the UI are logged in data/runs/ but never written to
data/results/, so demo clicks can't change the evaluation.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from cia.agent import analyze  # noqa: E402  (after load_dotenv)
from cia.agent.cache import LLMCache  # noqa: E402
from cia.agent.llm import FakeLLM, LLMError, from_env  # noqa: E402
from cia.agent.pipeline import SYSTEM_PROMPT  # noqa: E402
from cia.lineage import to_mermaid  # noqa: E402
from cia.models import Category, load_testset  # noqa: E402
from cia.report import render_markdown  # noqa: E402

MERMAID_JS = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs"
BADGE = {
    Category.HARD_BREAK: ("🔴", "will break"),
    Category.SILENT_CHANGE: ("🟠", "silent data change"),
    Category.LOCK_RISK: ("🟣", "lock / slowdown risk"),
    Category.SAFE: ("🟢", "safe"),
}
STATUS = {"ok": "✅ ok", "failed": "❌ failed", "incomplete": "⏸️ incomplete"}

st.set_page_config(page_title="Change Impact Agent", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------- helpers


@st.cache_data(ttl=10, show_spinner=False)
def db_ok() -> tuple[bool, str]:
    try:
        import psycopg

        from cia.db import conninfo

        with psycopg.connect(conninfo(), connect_timeout=2):
            return True, ""
    except Exception as e:  # noqa: BLE001
        return False, str(e).splitlines()[0] if str(e) else type(e).__name__


@st.cache_data(show_spinner=False)
def cases() -> list:
    return load_testset(ROOT / "eval" / "testset")


def badge(category: Category) -> str:
    icon, label = BADGE[category]
    return f"{icon} `{category.value}` ({label})"


def mermaid(source: str, height: int) -> None:
    # Inside st.tabs the frame starts at width 0 while its tab is hidden, and Mermaid would lay the
    # graph out at zero size. So draw only once the frame has a width.
    st.iframe(
        f"""<pre class="mermaid" style="background:#fff">{html.escape(source)}</pre>
        <p id="err" style="font:13px sans-serif;color:#b00"></p>
        <script type="module">
          let mermaid;
          try {{ mermaid = (await import("{MERMAID_JS}")).default; }}
          catch (e) {{ document.getElementById("err").textContent =
                         "Couldn't load the diagram library (offline?). The diagram source is shown above."; }}
          if (mermaid) {{
            mermaid.initialize({{ startOnLoad: false, theme: "default", securityLevel: "strict" }});
            const draw = () => document.body.clientWidth > 0
              ? mermaid.run({{ querySelector: ".mermaid" }}) : setTimeout(draw, 200);
            draw();
          }}
        </script>""",
        height=height,
    )


_PK_SQL = """
SELECT rc.relname, a.attname
FROM pg_constraint c
JOIN pg_class rc ON rc.oid = c.conrelid AND NOT rc.relispartition
JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY (c.conkey)
WHERE c.contype = 'p' AND c.connamespace = 'public'::regnamespace
"""
_FK_SQL = """
SELECT rc.relname, a.attname, fc.relname, af.attname
FROM pg_constraint c
JOIN pg_class rc ON rc.oid = c.conrelid AND NOT rc.relispartition
JOIN pg_class fc ON fc.oid = c.confrelid
JOIN LATERAL unnest(c.conkey, c.confkey) AS k(attnum, fattnum) ON true
JOIN pg_attribute a  ON a.attrelid = c.conrelid AND a.attnum = k.attnum
JOIN pg_attribute af ON af.attrelid = c.confrelid AND af.attnum = k.fattnum
WHERE c.contype = 'f' AND c.connamespace = 'public'::regnamespace
"""


@st.cache_resource(ttl=300, show_spinner="Reading the database structure …")
def db_schema() -> dict:
    """Structure only (names, types, keys, view lineage). Never row data."""
    from cia.db import connect
    from cia.lineage import LineageGraph
    from cia.lineage.sources import load_catalog

    with connect() as conn:
        graph = LineageGraph.from_database(conn, queries_dir=str(ROOT / "queries"))
        schema, _ = load_catalog(conn)
        pks = {(f"public.{t}", c) for t, c in conn.execute(_PK_SQL)}
        fks = [(f"public.{t}", c, f"public.{ft}", fc) for t, c, ft, fc in conn.execute(_FK_SQL)]
    columns = {f"{db}.{rel}".lower(): cols for db, rels in schema.items() for rel, cols in rels.items()}
    return {"graph": graph, "columns": columns, "pks": pks, "fks": fks}


CATEGORY_COLOR = {Category.HARD_BREAK: "#e5484d", Category.SILENT_CHANGE: "#f5a524",
                  Category.LOCK_RISK: "#8e4ec6", Category.SAFE: "#30a46c"}
KIND_STYLE = {  # vis-network node styles per object kind
    "table": {"color": {"background": "#f8f9fa", "border": "#868e96"}},
    "view": {"shapeProperties": {"borderRadius": 10}, "color": {"background": "#e7f0ff", "border": "#3b6fd8"}},
    "query": {"shapeProperties": {"borderDashes": [6, 4]}, "color": {"background": "#fff4e0", "border": "#d68a00"}},
}
_SHORT_TYPES = [("character varying", "varchar"), ("timestamp without time zone", "timestamp"),
                ("timestamp with time zone", "timestamptz"), ("double precision", "float8")]


def _short_type(t: str) -> str:
    for long, short in _SHORT_TYPES:
        t = t.replace(long, short)
    return t


def er_data(schema: dict, report=None, targets=(), show_reads: bool = True) -> dict:
    """DBeaver-style map: tables/views with their columns, FK lines and "read by" lines.

    With a report: only the changed table(s) and the objects the change reaches, colored by category.
    """
    graph, columns, pks, fks = schema["graph"], schema["columns"], schema["pks"], schema["fks"]
    fk_cols = {(t, c) for t, c, _, _ in fks}

    def relation(name: str) -> str:
        node = graph.g.nodes.get(name, {})
        return node.get("relation", name) if node.get("kind") == "column" else name

    reads = sorted({(graph.g.nodes[c].get("relation"), r) for c, r in graph.edges()
                    if graph.g.nodes[c].get("relation") not in (None, r)})
    names = set(columns) | set(graph.objects("query"))

    impact: dict[str, Category] = {}
    changed: set[str] = set()
    changed_cols: set[str] = set()
    keep = names
    if report is not None:
        for t in targets:
            try:
                resolved = graph.resolve(t)
            except KeyError:
                continue
            changed.add(relation(resolved))
            if resolved != relation(resolved):
                changed_cols.add(resolved)
        for f in report.findings:
            node = relation(f.object_name)
            if node not in impact or f.category.severity > impact[node].severity:
                impact[node] = f.category
        # what the change reaches: from the changed column if one was named, otherwise the whole table
        depth = {c: 0 for c in changed}
        for t in changed_cols or changed:
            for i in graph.downstream(t):
                depth[i.name] = min(depth.get(i.name, i.depth), i.depth)
        for n in impact:
            depth.setdefault(n, 1)
        keep = set(depth)

    nodes = []
    for n in sorted(keep):
        kind = graph.g.nodes[n].get("kind", "table") if n in graph.g else "table"
        short = n.removeprefix("public.")
        if kind == "query":
            used = sorted({a.removeprefix("public.") for a, b in reads if b == n})
            lines = [f"*{short}*", "reads: " + ", ".join(used)]
        else:
            lines = [f"*{short}*"]
            for col, typ in columns.get(n, {}).items():
                mark = "🔑" if (n, col) in pks else "🔗" if (n, col) in fk_cols else "  "
                line = f"{mark} {col}  {_short_type(typ)}"
                lines.append(f"*▶ {col}  {_short_type(typ)}  (changed)*" if f"{n}.{col}" in changed_cols else line)
        node = {"id": n, "label": "\n".join(lines), "shape": "box", **KIND_STYLE.get(kind, KIND_STYLE["table"]),
                "title": f"{kind}: {n}"}
        if n in impact:
            c = CATEGORY_COLOR[impact[n]]
            node["color"] = {"background": c, "border": c}
            node["font"] = {"color": "#ffffff"}
        if n in changed:
            node["borderWidth"] = 4
            node["color"] = {**node["color"], "border": "#212529"}
        nodes.append(node)

    edges, fk_pairs = [], {}
    for t, c, ft, fc in fks:
        if t in keep and ft in keep:
            fk_pairs.setdefault((t, ft), []).append(f"{t.removeprefix('public.')}.{c} → {ft.removeprefix('public.')}.{fc}")
    for (t, ft), cols in sorted(fk_pairs.items()):
        edges.append({"from": t, "to": ft, "title": "foreign key: " + "; ".join(cols),
                      "color": {"color": "#868e96"}, "width": 1.5})
    for a, b in reads if show_reads else ():
        if a in keep and b in keep:
            edges.append({"from": a, "to": b, "title": f"{b.removeprefix('public.')} reads {a.removeprefix('public.')}",
                          "dashes": [6, 4], "color": {"color": "#3b6fd8"}})
    if report is None:
        _place_in_columns(nodes, fks, graph)
    else:
        columns: dict[int, list[dict]] = {}
        for n in nodes:
            columns.setdefault(depth.get(n["id"], 1), []).append(n)
        _stack(columns, col_width=420)
    return {"nodes": nodes, "edges": edges}


def _stack(columns: dict[int, list[dict]], col_width: int = 290, gap: int = 26) -> None:
    """Fixed positions: column index -> x, boxes stacked top to bottom by their height."""
    for col, members in columns.items():
        y = 0
        for n in members:
            h = 17 * n["label"].count("\n") + 40
            n["x"], n["y"], n["physics"] = col * col_width, y + h / 2, False
            y += h + gap


def _place_in_columns(nodes: list[dict], fks, graph, col_width: int = 290, gap: int = 26,
                      max_height: int = 1100) -> None:
    """DBeaver-like tidy layout, computed once: tables by foreign-key depth (referenced tables on
    the left, tables that reference them further right), then views, then project queries."""
    parents: dict[str, set[str]] = {}
    for t, _, ft, _ in fks:
        if t != ft:
            parents.setdefault(t, set()).add(ft)

    def depth(n: str, seen=()) -> int:
        if n in seen:  # guard against FK cycles
            return 0
        return 1 + max((depth(p, seen + (n,)) for p in parents.get(n, ())), default=-1)

    def kind(n: str) -> str:
        return graph.g.nodes[n].get("kind", "table") if n in graph.g else "table"

    columns: dict[int, list[dict]] = {}
    tables = [n for n in nodes if kind(n["id"]) == "table"]
    for n in tables:
        columns.setdefault(depth(n["id"]), []).append(n)
    next_col = max(columns, default=-1) + 1
    for k in ("view", "query"):  # views and queries go in their own columns, wrapped when too tall
        col, height = next_col, 0
        for n in [n for n in nodes if kind(n["id"]) == k]:
            h = 17 * n["label"].count("\n") + 40
            if height and height + h > max_height:
                col, height = col + 1, 0
            columns.setdefault(col, []).append(n)
            height += h + gap
        next_col = max(columns, default=next_col - 1) + 1

    _stack(columns, col_width, gap)


VIS_JS = "https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"
MAP_HEIGHT = 560  # starting height; TAB_LAYOUT_JS then stretches the map to fill the window
MAP_HELP = "Scroll to zoom · drag the background to pan · drag a box to move it · ⤢ (bottom right) shows everything"


def network(data: dict, height: int, layered: bool) -> None:  # layered=False: nodes carry x/y
    """Static map: the layout is computed once, then physics is switched off (nothing moves on its own).

    No hover effects. You can still drag nodes, zoom and pan.
    """
    layout = ('{ hierarchical: { direction: "LR", sortMethod: "directed", levelSeparation: 380, nodeSpacing: 30 } }'
              if layered else '{}')
    physics = 'false'  # never moves on its own
    st.iframe(  # only names/columns from the schema go in here, never LLM output
        f"""<div id="net" style="height:calc(100vh - 40px);border:1px solid #dee2e6;border-radius:8px"></div>
        <div id="msg" style="font:13px sans-serif;color:#666;margin-top:6px"></div>
        <script src="{VIS_JS}"></script>
        <script>
        const DATA = {json.dumps(data)};
        const msg = document.getElementById("msg");
        function start() {{
          if (!window.vis) {{ msg.textContent = "Couldn't load the graph library (offline?)."; return; }}
          if (document.body.clientWidth === 0) {{ setTimeout(start, 200); return; }}  // hidden tab
          msg.textContent = "Laying out …";
          const net = new vis.Network(document.getElementById("net"),
            {{ nodes: new vis.DataSet(DATA.nodes), edges: new vis.DataSet(DATA.edges) }}, {{
            layout: {layout},
            physics: {physics},
            interaction: {{ hover: false, tooltipDelay: 200, navigationButtons: true }},
            nodes: {{ shape: "box", margin: 10, font: {{ multi: "md", align: "left", face: "monospace", size: 13 }},
                      scaling: {{ label: {{ drawThreshold: 3 }} }} }},
            edges: {{ arrows: {{ to: {{ enabled: true, scaleFactor: 0.6 }} }}, smooth: {{ type: "dynamic" }} }},
          }});
          const done = () => {{
            net.setOptions({{ physics: false }});
            net.fit();  // always start with the whole map in view; scroll to zoom in
            msg.textContent = `${{DATA.nodes.length}} objects`;  // help text is outside the frame (it wraps)
          }};
          done();
          let t;  // the frame is resized to fit the window: lay the map out again for the new size
          window.addEventListener("resize", () => {{ clearTimeout(t); t = setTimeout(done, 150); }});
        }}
        start();
        </script>""",
        height=height,
    )


def llm_settings() -> str:
    provider = os.getenv("LLM_PROVIDER", "gemini")
    model = os.getenv("LLM_MODEL", "") or "(LLM_MODEL not set)"
    key = os.getenv("GEMINI_API_KEY" if provider == "gemini" else "LLM_API_KEY", "")
    return f"{provider} · `{model}` · key {'set' if key else 'missing'}"


# ---------------------------------------------------------------- sidebar: input + settings

st.session_state.setdefault("page", "analysis")


def _go(page: str) -> None:  # runs before the rerun, so the buttons below already show the new page
    st.session_state["page"] = page


ok, why = db_ok()
run = False
runs_every, runs_fake, runs_day = False, False, "All days"
# Narrow sidebar: the two page buttons go on two rows instead of being cut to "A…" / "R…".
SIDEBAR_CSS = """<style>
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
  min-width: 130px; }
</style>"""

with st.sidebar:
    st.html(SIDEBAR_CSS)
    page = st.session_state["page"]
    nav1, nav2 = st.columns(2)
    nav1.button("🛡️ Analysis", width="stretch", type="primary" if page == "analysis" else "secondary",
                on_click=_go, args=("analysis",))
    nav2.button("📊 Runs", width="stretch", type="primary" if page == "runs" else "secondary",
                on_click=_go, args=("runs",))

    if page == "analysis":
        st.header("Change")
        source = st.radio("Input", ["Test case", "Paste SQL"], horizontal=True, label_visibility="collapsed")
        expected = None
        if source == "Test case":
            all_cases = cases()
            by_id = {c.id: c for c in all_cases}  # only the id in the box, so it fits a narrow sidebar
            picked = by_id[st.selectbox("Test case", list(by_id), index=1 if len(by_id) > 1 else 0)]
            case_id, migration, expected = picked.id, picked.migration, picked.category
            st.code(migration.strip(), language="sql", wrap_lines=True)
            st.caption(f"Expected: `{picked.category.value}`" + (f" · {picked.notes}" if picked.notes else ""))
        else:
            migration = st.text_area("Migration SQL", height=160,
                                     placeholder="ALTER TABLE film ALTER COLUMN replacement_cost TYPE integer;")
            case_id = "ui-" + hashlib.sha256(migration.encode()).hexdigest()[:8]

        st.header("Settings")
        ai_mode = st.radio(
            "AI",
            ["Gemini, reuse cached replies", "Gemini, always call", "Offline (fake AI)"],
            help="Cached: the same facts as before reuse the saved reply (no API call, no quota). "
                 "Offline: a scripted reply, no API call at all. In every mode the facts come from "
                 "the real shadow test.",
        )
        fake = ai_mode.startswith("Offline")
        use_cache = ai_mode.endswith("cached replies")
        st.caption(f"AI: {'fake (offline)' if fake else llm_settings()}")
        st.caption("Database: " + ("🟢 connected" if ok else f"🔴 not reachable — run `make up` ({why})"))
        run = st.button("Analyze", type="primary", width="stretch", disabled=not migration.strip() or not ok)
    else:
        st.header("Runs")
        runs_every = st.toggle("Count every run", value=False, help="Off: only the latest run of each case counts.")
        runs_fake = st.toggle("Include fake-AI runs", value=False)
        run_days = sorted((d.name for d in (ROOT / "data" / "runs").glob("*") if d.is_dir()), reverse=True)
        runs_day = st.selectbox("Day", ["All days"] + run_days)
        st.caption("Statistics from the run logs in `data/runs/` on this computer.")


# ---------------------------------------------------------------- run

st.title("🛡️ Change Impact Agent")
st.caption("Tests a database change on a disposable copy, explains what breaks, and suggests a safer way. "
           "The AI only sees metadata, never row data.")

if run:
    try:
        llm = FakeLLM() if fake else from_env()
    except LLMError as e:
        st.error(f"AI not configured: {e}. Check `.env`, or choose *Offline*.")
    else:
        with st.spinner("Running: parse → dependency map → ML → shadow test → AI …"):
            result = analyze(
                migration, case_id, llm,
                queries_dir=str(ROOT / "queries"),
                cache=LLMCache(ROOT / "data" / "llm_cache", enabled=use_cache and not fake),
                runs_dir=ROOT / "data" / "runs",
                results_dir=None,  # demo runs never reach the scorer
            )
        st.session_state["result"] = (result, expected)
        st.session_state["ai_used"] = (
            "offline fake AI (scripted reply, no API)" if fake
            else f"{os.getenv('LLM_PROVIDER', 'gemini').capitalize()} `{os.getenv('LLM_MODEL', '')}`")
        st.session_state["jump"] = st.session_state.get("jump", 0) + 1


def _short_name(name: str) -> str:
    """`public.film_list` -> `film_list`, `query:revenue` -> `revenue`."""
    return name.removeprefix("public.").removeprefix("query:")


# Pagila's built-in views carry no COMMENT in the database, so describe them here.
VIEW_TEXT = {
    "public.actor_info": "each actor and the films they appear in, by category",
    "public.customer_list": "customers with address, city, country, phone and store",
    "public.film_list": "films with category, price, length, rating and actors",
    "public.nicer_but_slower_film_list": "same as film_list, with actor names in proper case",
    "public.rental_by_category": "total rental revenue per film category",
    "public.sales_by_film_category": "total sales per film category",
    "public.sales_by_store": "total sales per store, with its city, country and manager",
    "public.staff_list": "staff with address, city, country, phone and store",
}
EFFECT_TEXT = {
    Category.HARD_BREAK: "Stops working",
    Category.SILENT_CHANGE: "Still runs, but returns different data",
    Category.LOCK_RISK: "Blocked while the change runs",
    Category.SAFE: "No problem",
}
DEP_EFFECT = {
    Category.HARD_BREAK: "stops working",
    Category.SILENT_CHANGE: "returns different data",
    Category.LOCK_RISK: "waits during the change",
    Category.SAFE: "no problem",
}
OWN_EFFECT = {
    Category.HARD_BREAK: "Breaks",
    Category.SILENT_CHANGE: "Its data changes",
    Category.LOCK_RISK: "Locked during the change",
    Category.SAFE: "No problem",
}
ICON_TEXT = [  # legend under the "What is affected" table
    ("🔴", "breaks"), ("🟠", "data quietly changes"), ("🟣", "table gets locked"), ("🟢", "no problem"),
    ("✏️", "changed, nothing reads it"), ("🔗", "not changed, but used by something that broke"),
]
VERDICT_TEXT = {
    Category.HARD_BREAK: "Something that depends on this change will fail with an error.",
    Category.SILENT_CHANGE: "No errors, but some results will quietly be different.",
    Category.LOCK_RISK: "It works, but it locks a big table while it runs, so other work waits.",
    Category.SAFE: "Nothing that depends on this change breaks or changes.",
}


def _changed(result) -> set[str]:
    out = set()
    for t in result.targets:
        try:
            out.add(result.graph.resolve(t))
        except (AttributeError, KeyError):
            pass
    return out


def _kind_of(result, name: str) -> str:
    if name.startswith("query:"):
        return "query"
    try:
        return result.graph.g.nodes[name].get("kind", "object")
    except (AttributeError, KeyError):
        return "object"


def _display_name(result, name: str) -> str:
    """Project SQL files show as their file path; database objects without the schema."""
    if _kind_of(result, name) == "query":
        return f"queries/{_short_name(name)}.sql"
    return _short_name(name)


def _dependent_label(result, name: str) -> str:
    """Where the object lives and what it shows, as HTML."""
    kind = _kind_of(result, name)
    if kind == "query":
        try:
            sql = result.graph.g.nodes[name].get("sql") or ""
        except (AttributeError, KeyError):
            sql = ""
        what = next((ln.strip("- ").strip() for ln in sql.splitlines() if ln.strip().startswith("--")),
                    "").removeprefix("Report:").strip()
        where = "a report file in this project, not in the database"
    else:
        what, where = VIEW_TEXT.get(name, ""), "a view in the database"
    return (f"<b>{_html(_display_name(result, name))}</b> ({where})"
            + (f": {_html(what)}" if what else ""))


def _tables_read(result, name: str) -> set[str]:
    """Base tables a view/report reads columns from."""
    try:
        rels = {c.rsplit(".", 1)[0] for c in result.graph.reads(name)}
    except (AttributeError, KeyError):
        return set()
    return {r for r in rels if _kind_of(result, r) == "table"}


def _happened(result, f) -> str:
    """What the test saw, in one plain line (HTML). Evidence formats come from cia.shadow.runner."""
    import re
    ev, cat, name = f.evidence or "", f.category, f.object_name
    kind = _kind_of(result, name)
    if kind in ("query", "view", "materialized_view"):
        if cat == Category.HARD_BREAK:
            err = re.sub(r"\b\w+\.(\w+)", r"\1", ev.removeprefix("fails after the change: "))
            return "Error: " + _html(err)
        if cat == Category.SILENT_CHANGE:
            m = re.match(r"results differ: (\d+) of (\d+) rows", ev)
            word = "Report" if kind == "query" else "View"
            return f"{word} results change: {m[1]} of {m[2]} rows are different" if m else _html(ev)
        return "Has to wait while the table is locked"
    if cat == Category.SILENT_CHANGE:
        m = re.search(r"\((\d+) rows\)", ev)
        col = _html(f"`{name.rpartition('.')[2]}`") if kind == "column" else "this table"
        return f"Values in {col} change" + (f" ({m[1]} rows)" if m else "")
    if cat == Category.LOCK_RISK:
        m = re.search(r"held for (\d+) ms on ~([\d,]+) rows \(blocks (.+)\)", ev)
        return (f"Table locked for about {int(m[1]) / 1000:.1f} s: {m[3]} on ~{m[2]} rows wait"
                if m else _html(ev))
    return _html(ev or OWN_EFFECT[cat])


def _render_impact(result, report) -> None:
    """One row per table: the changed table first, then the tables linked to it, with test results."""
    targets = sorted(_changed(result))
    by_name = {f.object_name: f for f in report.findings}
    order = {Category.HARD_BREAK: 0, Category.SILENT_CHANGE: 1, Category.LOCK_RISK: 2, Category.SAFE: 3}

    # changed table -> changed columns ([] = the whole table)
    changed: dict[str, list[str]] = {}
    for t in targets:
        if _kind_of(result, t) == "column":
            table, _, col = t.rpartition(".")
            changed.setdefault(table, []).append(col)
        else:
            changed.setdefault(t, [])

    # every view/report that depends on the change
    deps: set[str] = set()
    for t in targets:
        try:
            deps |= {i.name for i in result.graph.downstream(t)}
        except (AttributeError, KeyError):
            pass
    deps |= {f.object_name for f in report.findings
             if _kind_of(result, f.object_name) in ("view", "query", "materialized_view")}

    def dep_category(d):
        f = by_name.get(d)
        return f.category if f is not None else None

    def dep_line(d, named: bool) -> str:
        f = by_name.get(d)
        tag = f" <span style='color:grey;font-size:0.9em'>· {_html(_display_name(result, d))}</span>" if named else ""
        if f is not None and f.category != Category.SAFE:
            return f"{BADGE[f.category][0]} {_happened(result, f)}{tag}"
        if d in report.checked or f is not None:
            return f"🟢 Results stay the same{tag}"
        return f"⚪ Not compared{tag}"

    deps_sorted = sorted(deps, key=lambda d: (order.get(dep_category(d), 4), d))
    try:
        fks = db_schema()["fks"]
    except Exception:  # noqa: BLE001 - the report still works without foreign keys
        fks = []

    rows = []

    def row(icon, table, connection, test):
        rows.append(f"<tr><td>{icon}</td><td><b>{_html(_short_name(table))}</b></td>"
                    f"<td>{connection}</td><td>{test}</td></tr>")

    # 1. the changed tables
    for table, cols in changed.items():
        word = "view" if _kind_of(result, table) == "view" else "table"
        connection = f"<b>The {word} you changed</b>"
        if cols:
            connection += " (column " + ", ".join(_html(f"`{c}`") for c in cols) + ")"
        items = []
        own = [by_name[n] for n in [table] + [f"{table}.{c}" for c in cols] if n in by_name]
        for f in own:
            items.append(f"{BADGE[f.category][0]} {_happened(result, f)}")
        mine = [d for d in deps_sorted if table in _tables_read(result, d) or not _tables_read(result, d)]
        if mine:
            connection += "<br>Read by: " + "; ".join(_dependent_label(result, d) for d in mine)
            items += [dep_line(d, named=len(mine) > 1) for d in mine]
        else:
            connection += "<br>No view or report reads it."
        cats = [f.category for f in own] + [c for c in map(dep_category, mine) if c]
        worst = min(cats, key=lambda c: order[c]) if cats else None
        icon = BADGE[worst][0] if worst and worst != Category.SAFE else "🟢" if cats else "✏️"
        row(icon, table, connection, "<br>".join(items) or "—")

    # 2. tables linked to a changed table: by foreign key, or read together by the same view/report
    related: dict[str, dict] = {}
    for ct, cc, ft, fc in fks:
        for here, here_col, other in ((ct, cc, ft), (ft, fc, ct)):
            if here in changed and other not in changed:
                cols = changed[here]
                info = related.setdefault(other, {"fk": [], "deps": []})
                info["fk"].append((f"`{_short_name(ct)}.{cc}` → `{_short_name(ft)}.{fc}`",
                                   bool(cols) and here_col in cols, here))
    for d in deps_sorted:
        tables = _tables_read(result, d)
        for other in tables - set(changed):
            if tables & set(changed):
                related.setdefault(other, {"fk": [], "deps": []})["deps"].append(d)

    def rel_key(item):
        name, info = item
        cats = [c for c in map(dep_category, info["deps"]) if c]
        return (min((order[c] for c in cats), default=4), not info["deps"], name)

    def bad(d) -> bool:
        f = by_name.get(d)
        return f is not None and f.category != Category.SAFE

    quiet = []  # linked, but nothing happened through them
    for other, info in sorted(related.items(), key=rel_key):
        bad_deps = [d for d in info["deps"] if bad(d)]
        key_hits = [(link, here) for link, uses_changed, here in info["fk"] if uses_changed]
        if not bad_deps and not key_hits:
            quiet.append(other)
            continue
        connection, test = [], ["Not changed itself."]
        for link, here in key_hits:
            connection.append(f"Foreign key {_html(link)}")
            test.append("⚠️ This foreign key uses the column you changed.")
        for d in bad_deps:
            with_ = ", ".join(_html(f"`{_short_name(t)}`") for t in sorted(_tables_read(result, d) & set(changed)))
            connection.append(f"Read together with {with_} by <b>{_html(_display_name(result, d))}</b>")
            problem = {Category.HARD_BREAK: "fails", Category.SILENT_CHANGE: "gives different results",
                       Category.LOCK_RISK: "has to wait"}[by_name[d].category]
            test.append(f"{BADGE[by_name[d].category][0]} <b>{_html(_display_name(result, d))}</b> {problem}")
        row("🔗", other, "<br>".join(connection), "<br>".join(dict.fromkeys(test)))

    st.markdown(
        "<table style='width:100%;table-layout:fixed'><colgroup><col style='width:5%'>"
        "<col style='width:17%'><col style='width:39%'><col style='width:39%'></colgroup>"
        "<tr><th></th><th>Table</th><th>How it is connected to your change</th>"
        "<th>What happened in the test</th></tr>" + "".join(rows) + "</table>", unsafe_allow_html=True)
    used = "".join(r.split("</td>", 1)[0] for r in rows)
    legend = [f"{icon} {text}" for icon, text in ICON_TEXT if icon in used]
    st.caption(" · ".join(legend))
    if quiet:
        names = ", ".join(f"`{_short_name(t)}`" for t in quiet)
        note = (" Writes to them that check a foreign key may wait while the table is locked."
                if report.category == Category.LOCK_RISK else "")
        st.markdown(f"Connected to the changed table (by a foreign key or a view that reads both), "
                    f"but not affected: {names}.{note}")


def _sql_block(statements) -> str:
    return "\n".join(stmt.strip().rstrip(";") + ";" for stmt in statements if stmt.strip())


def _html(text: str) -> str:
    """Escape for an HTML cell; `code` spans become <code>."""
    import html
    import re
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(str(text)).replace("\n", " "))


def _ml_lines(report) -> list[str]:
    """Plain-language lines for the ML model's guess."""
    lines, differs = [], False
    for p in report.ml_prediction.values():
        size = "this table as it is now" if p.get("table_rows") is None else f"the same table with {p['table_rows']:,} rows"
        if not p.get("supported"):
            lines.append(f"- For {size}: no guess (this kind of change is not covered by the model).")
            continue
        conf = max((p.get("probabilities") or {}).values(), default=0.0)
        cat = p.get("category")
        try:
            cat = Category(getattr(cat, "value", cat))
            guess = f"{BADGE[cat][0]} {BADGE[cat][1]}"
            differs |= p.get("table_rows") is None and cat != report.category
        except ValueError:
            guess = str(cat)
        lines.append(f"- For {size}: **{guess}** ({conf:.0%} sure)")
    if differs:
        lines.append("\nThe model's guess differs from the real test, so the test result is used.")
    return lines


def render_analysis() -> None:
    if "result" not in st.session_state:
        st.info("Pick a test case or paste a migration on the left, then press **Analyze**.")
        return
    result, expected = st.session_state["result"]
    report = result.report
    if result.status != "ok":
        st.error(f"{STATUS[result.status]} ({result.error_kind}): {result.error}")
    if report is None:
        return

    icon, label = BADGE[report.category]
    affected = [f for f in report.findings if f.category != Category.SAFE]
    verdict = (f"#### {icon} Result: {label.capitalize()}\n"
               f"{VERDICT_TEXT[report.category]}  \n"
               f"Affected objects: **{len(affected)}** · Risk score: **{report.risk_score:g}/100**")
    {Category.HARD_BREAK: st.error, Category.SILENT_CHANGE: st.warning,
     Category.LOCK_RISK: st.warning, Category.SAFE: st.success}[report.category](verdict)
    facts = [f"**How it was checked:** the change was run on a throw-away copy of the database, and "
             f"{len(report.checked)} views/queries were compared before and after"]
    if expected is not None:
        facts.append(f"**Expected result for this test case:** {BADGE[expected][1]} "
                     + ("✓ matches" if expected == report.category else "✗ does not match"))
    ai = st.session_state.get("ai_used", "")
    if ai.startswith("offline"):
        facts.append(f"**AI:** {ai}")
    else:
        facts.append(f"**AI:** {ai} · **API calls this run:** {result.llm_calls}"
                     + (" (the same facts were analyzed before, so the saved reply was reused: no cost)"
                        if result.llm_calls == 0 else ""))
    facts.append(f"**Time:** {result.duration_ms / 1000:.1f} s")
    st.caption("  \n".join(facts))

    tab_report, tab_diagram, tab_ai, tab_md = st.tabs(["Report", "Dependency diagram", "What the AI saw",
                                                       "Markdown"])
    with tab_report:
        explanation = (report.explanation or "").partition("\n\n**Model vs. test:** ")[0]

        st.markdown("##### 1. What happens (AI's explanation)")
        st.markdown(explanation.strip() or "_No explanation._")

        st.markdown("##### 2. What is affected")
        _render_impact(result, report)

        if report.safer_plan:
            st.markdown("##### 3. AI suggestion: a safer way to make this change")
            st.markdown(report.safer_plan)
            checks = result.plan_checks
            first = checks[-1]["plan_sql"] if checks else []
            if first:
                st.markdown("**SQL for step 1** (this is what was tested):")
                st.code(_sql_block(first), language="sql", wrap_lines=True)
            if report.plan_verified is True:
                st.success("✅ **Step 1 test: passed.** Running it on the copy broke nothing and changed no data.")
            elif report.plan_verified is False:
                st.error(f"❌ **Step 1 test: failed** after {len(checks)} attempts. Do not use it as is.")
            elif checks:
                st.warning("⚠️ **Step 1 could not be tested:** " + "; ".join(checks[-1]["lines"]))

        if report.ml_prediction:
            st.markdown("##### " + ("4" if report.safer_plan else "3") + ". ML model's guess (advice only, not a test)")
            st.markdown("\n".join(_ml_lines(report)))

        with st.expander("More details (what was compared, limits of this check, every plan attempt)"):
            st.markdown("**Compared before and after the change:** "
                        + (", ".join(f"`{_display_name(result, c)}`" for c in report.checked) or "nothing"))
            if report.limitations:
                st.markdown("**Limits of this check**\n" + "\n".join(f"- {item}" for item in report.limitations))
            for c in result.plan_checks:
                mark = {"passed": "✅", "failed": "❌", "rejected": "⛔"}.get(c["status"], "⚠️")
                st.markdown(f"**Safer-plan attempt {c['attempt']}:** {mark} {c['status']}")
                st.code(_sql_block(c["plan_sql"]) or "(empty)", language="sql", wrap_lines=True)
                st.code("\n".join(c["lines"]), language="text")

    with tab_diagram:
        categories = {f.object_name: f.category for f in report.findings}
        targets = []
        for t in result.targets:
            try:
                targets.append(result.graph.resolve(t))
            except (KeyError, AttributeError):
                pass
        if targets:
            src = to_mermaid(result.graph, targets, categories)
            mermaid(src, height=120 + 60 * src.count("-->"))
            st.caption("Grey box = what you changed · arrow = \"is read by\" · plain box = view in the database · "
                       "rounded shape = report SQL file in `queries/` (not in the database)  \n"
                       "🔴 will break · 🟠 results change · 🟣 has to wait (lock) · 🟢 no problem")
        else:
            if not result.targets:
                st.write("The migration parser didn't recognise this statement, so there's no changed table or "
                         "column to draw from. The result above still comes from the shadow test, which runs "
                         "every statement.")
            else:
                st.write("The changed object isn't in the dependency map yet (for example a column the change "
                         "adds), so nothing depends on it.")

    with tab_ai:
        st.caption("This is exactly what left this computer: the fixed instructions plus a facts message. "
                   "Names, types, counts and categories only. No row values, no database address, no key.")
        with st.expander("Instructions (system prompt)"):
            st.code(SYSTEM_PROMPT, language="text")
        st.code(result.prompt or "(the analysis stopped before the AI was called)", language="text")
        if result.log_path:
            log = result.log_path.relative_to(ROOT) if result.log_path.is_absolute() else result.log_path
            st.caption(f"Full run log: `{log}`")

    with tab_md:
        md = render_markdown(report, result.graph, result.targets) if result.graph else ""
        st.download_button("Download report (.md)", md, file_name=f"{result.case_id}.md", mime="text/markdown")
        st.code(md, language="markdown")


def render_map() -> None:
    if not ok:
        st.warning("The database isn't reachable, so there's no map to draw. Run `make up`.")
        return
    analysis = st.session_state.get("result", (None, None))[0]
    has_change = bool(analysis and analysis.report and analysis.targets)
    only_change = st.toggle(
        "Show this change's diagram" + (f" ({analysis.case_id})" if has_change else ""),
        value=False, disabled=not has_change,
        help="Only the changed table and the objects it reaches, colored by the analysis. "
             "Run an analysis first." if not has_change else
             "Only the changed table and the objects it reaches, colored by the analysis.",
    )
    schema = db_schema()
    reads_label = "Show which views and queries read each table (blue dashed lines)"
    if only_change:  # still shown (locked on), so the map keeps its size when you switch
        show_reads = st.toggle(reads_label, value=True, disabled=True, key="show_reads_change",
                               help="Always on in the change's diagram.")
    else:
        show_reads = st.toggle(reads_label, value=False, key="show_reads")
    if only_change:
        data = er_data(schema, analysis.report, analysis.targets)
        network(data, height=MAP_HEIGHT, layered=False)
        st.caption("🔴 will break · 🟠 silent change · 🟣 lock risk · 🟢 connected but safe · "
                   "thick border = the changed table · ▶ = the changed column")
        st.caption(MAP_HELP)
    else:
        network(er_data(schema, show_reads=show_reads), height=MAP_HEIGHT, layered=False)
        st.caption("🔑 primary key · 🔗 foreign key · grey line = foreign key · grey box = table · "
                   "blue rounded = view · orange dashed = project query")
        st.caption(MAP_HELP)


# Page layout that has to happen in the browser (tab switches don't rerun Python):
# - less empty space at the top: Streamlit's toolbar is see-through (its buttons sit left and
#   right of the tabs), and the page starts closer to the top;
# - both tab bars (Analysis / Database map, and Report / Dependency diagram / ...) stay pinned at
#   the top while the page scrolls;
# - clicking Analysis, or a tab in the row below it (Report, Dependency diagram, ...), scrolls the
#   title away, so both tab rows sit at the top and the tab's content starts right under them;
# - Database map is a fixed page: the title is hidden, the page doesn't scroll, and the map
#   fills the window below the toggles (the legend lines stay under it).
# Fixed script: no user or AI input goes in here.
TAB_LAYOUT_JS = """<script>
{  // own block: both scripts run in the same page, so their names must not clash
const W = window.parent, D = W.document;
const TOP = 0, BAR = 40, PAD = 40;  // tab bar pinned at the very top; one tab bar; page top padding
if (!W.__ciaTabLayout) {
  W.__ciaTabLayout = true;
  const css = D.createElement("style");
  const bg = W.getComputedStyle(D.querySelector(".stApp") || D.body).backgroundColor;
  css.textContent = `
    [data-testid="stHeader"] { background: transparent; }
    /* the toolbar covers the top of the page (and the pinned tab bar): let clicks through it,
       except on its own buttons and links */
    [data-testid="stHeader"], [data-testid="stHeader"] * { pointer-events: none !important; }
    [data-testid="stHeader"] button, [data-testid="stHeader"] button *,
    [data-testid="stHeader"] a, [data-testid="stHeader"] a * { pointer-events: auto !important; }
    [data-testid="stMainBlockContainer"] { padding-top: ${PAD}px; padding-bottom: 48px; }
    [data-testid="stTabs"] [role="tablist"] {
      position: sticky; top: ${TOP}px; z-index: 990; background: ${bg}; }
    [data-testid="stTabs"] [role="tabpanel"] [data-testid="stTabs"] [role="tablist"] {
      top: ${TOP + BAR}px; z-index: 980; }
    /* a short tab (Dependency diagram, Markdown) still fills the screen under both tab rows,
       so the page can scroll far enough to put the rows at the top */
    [data-testid="stTabs"] [role="tabpanel"] [data-testid="stTabs"] [role="tabpanel"] {
      min-height: calc(100vh - ${TOP + 2 * BAR}px); }
    .cia-map-page [data-testid="stMain"] { overflow: hidden; }
    .cia-map-page [data-testid="stMainBlockContainer"] { padding-top: 12px; padding-bottom: 0; }
    .cia-map-page .cia-title { display: none; }
    /* map frame height, computed by fitMap(); a new frame (after a toggle) gets it right away */
    .cia-map-page [role="tabpanel"] [data-testid="stElementContainer"]:has(> [data-testid="stIFrame"]) {
      flex: 0 0 var(--cia-map-h, 560px) !important; height: var(--cia-map-h, 560px) !important; }
    .cia-map-page [role="tabpanel"] [data-testid="stIFrame"] { height: var(--cia-map-h, 560px) !important; }`;
  D.head.appendChild(css);

  const main = () => D.querySelector('[data-testid="stMain"]');
  const pageTabs = () => main() && main().querySelector('[data-testid="stTabs"]');

  function mapPage() {  // on the Database map tab: no title, no page scrolling
    const tabs = pageTabs();
    const sel = tabs && tabs.querySelector('[role="tablist"] [role="tab"][aria-selected="true"]');
    const on = !!sel && sel.textContent.trim() === "Database map";
    let e = tabs;  // everything above the tabs (the title and its caption)
    while (e && e.parentElement && !e.parentElement.matches('[data-testid="stVerticalBlock"]')) e = e.parentElement;
    for (let p = e && e.previousElementSibling; p; p = p.previousElementSibling) p.classList.add("cia-title");
    if (on !== D.body.classList.contains("cia-map-page")) {
      D.body.classList.toggle("cia-map-page", on);
      if (on) main().scrollTop = 0;
    }
    return on;
  }

  D.addEventListener("click", (e) => {
    const tab = e.target.closest && e.target.closest('[role="tab"]');
    const tabs = tab && tab.closest('[data-testid="stTabs"]');
    if (!tabs || !main()) return;
    const nested = tabs !== pageTabs();
    setTimeout(() => {  // measured after the switch: the new tab can be shorter or taller
      if (!nested && mapPage()) { fitMap(); return; }
      const offset = tabs.getBoundingClientRect().top - (nested ? TOP + BAR : TOP);
      main().scrollTo({ top: main().scrollTop + offset, behavior: "smooth" });  // both rows end up at the top
    }, 30);
  }, true);

  function fitMap() {  // map height = window - everything above it - the legend lines below it
    if (!mapPage()) return;
    for (const f of D.querySelectorAll('iframe')) {
      let net;
      try { net = f.contentDocument && f.contentDocument.getElementById("net"); } catch (_) {}
      const panel = f.closest('[role="tabpanel"]'), box = f.closest('[data-testid="stElementContainer"]');
      if (!net || !panel || !box || f.offsetParent === null) continue;
      const br = box.getBoundingClientRect();
      const last = Math.max(...[...panel.querySelectorAll('[data-testid="stElementContainer"]')]
        .map(e => e.getBoundingClientRect().bottom));
      const h = Math.max(320, Math.floor(W.innerHeight - br.top - (last - br.bottom) - 20));
      const cur = parseFloat(D.body.style.getPropertyValue("--cia-map-h")) || 0;
      if (Math.abs(cur - h) > 2) D.body.style.setProperty("--cia-map-h", h + "px");
    }
  }
  W.setInterval(fitMap, 300);  // also catches a new map frame after a toggle reruns the page
}
}
</script>"""


# After a new analysis: open Analysis > Report and scroll the title away, so the report is at the
# top of the window (even if you pressed Analyze while looking at the Database map).
JUMP_TO_REPORT_JS = """<script>
{  // own block: both scripts run in the same page, so their names must not clash
const W = window.parent, D = W.document, RUN = __RUN__;
if (W.__ciaJump !== RUN) {
  W.__ciaJump = RUN;
  const tab = (name) => [...D.querySelectorAll('[role="tab"]')].find(t => t.textContent.trim() === name);
  let tries = 0;
  const go = () => {
    const a = tab("Analysis"), r = tab("Report");
    if (!a || !r) { if (++tries < 40) setTimeout(go, 100); return; }
    if (a.getAttribute("aria-selected") !== "true") a.click();
    setTimeout(() => {
      if (r.getAttribute("aria-selected") !== "true") r.click();
      const main = D.querySelector('[data-testid="stMain"]');
      const tabs = main && main.querySelector('[data-testid="stTabs"]');
      if (tabs) setTimeout(() => main.scrollTo({ top: main.scrollTop + tabs.getBoundingClientRect().top,
                                                 behavior: "smooth" }), 120);
    }, 120);
  };
  go();
}
}
</script>"""


def _local_time(run) -> str:
    """Local start time from the log file name (<HHMMSS>_<case>.jsonl) and its day folder."""
    stem = run.path.stem
    t = f"{stem[0:2]}:{stem[2:4]}:{stem[4:6]}" if stem[:6].isdigit() else ""
    return f"{run.day} {t}".strip()


def render_runs(every_run: bool, include_fake: bool, day: str) -> None:
    from datetime import date

    from cia.agent import runstats

    root = ROOT / "data" / "runs"
    every = runstats.load_runs(root, day=None if day == "All days" else day, include_fake=include_fake)
    if not every:
        st.info("No run logs yet. Analyze a case first (here, or with `cia analyze`).")
        return
    runs = every if every_run else runstats.latest_per_case(every)
    s = runstats.summarize(runs, every)
    expected = {c.id: c.category.value for c in cases()}
    graded = [r for r in runs if r.case in expected]
    matched = sum(r.status == "ok" and r.category == expected[r.case] for r in graded)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Runs" if every_run else "Cases", len(runs))
    m2.metric("Finished ok", f"{s['status'].get('ok', 0)}/{len(runs)}")
    m3.metric("Expected answer", f"{matched}/{len(graded)}" if graded else "-",
              help="Sanity check against the test set: failed or incomplete runs count as wrong. "
                   "The official score comes from eval/score.py.")
    m4.metric("Safer plans passed", f"{s['plan'].get('passed', 0)}/{s['plan_cases']}" if s["plan_cases"] else "-")
    m5.metric("API requests today", s["requests_per_day"].get(date.today().isoformat(), 0),
              help="Requests that reached the provider today, from every run (re-runs and errors use quota too).")

    g1, g2 = st.columns(2)
    with g1:
        st.caption("API requests per day (free quota used)")
        per_day = s["requests_per_day"]
        if per_day:
            st.bar_chart(pd.DataFrame({"requests": list(per_day.values())}, index=list(per_day)))
        else:
            st.write("No API requests (everything came from the cache).")
    with g2:
        st.caption("Result category" + (" (every run)" if every_run else " (latest run per case)"))
        cats = s["category"]
        if cats:
            st.bar_chart(pd.DataFrame({"cases": list(cats.values())}, index=list(cats)))

    status_icon = {"ok": "✅ ok", "failed": "❌ failed", "incomplete": "⏸️ incomplete", "unfinished": "⚠️ unfinished"}
    rows = []
    for r in sorted(runs, key=lambda r: r.started, reverse=True):
        exp = expected.get(r.case, "")
        plan = {True: "✅ passed", False: "❌ failed"}.get(r.plan_verified, "-" if not r.plan_statuses else "not tested")
        rows.append({
            "started": _local_time(r), "case": r.case, "status": status_icon.get(r.status, r.status),
            "category": r.category, "expected": exp,
            "match": "" if not exp else ("✓" if r.status == "ok" and r.category == exp else "✗"),
            "plan": plan + (f" ({len(r.plan_statuses)}×)" if r.plan_statuses else ""),
            "API requests": r.api_requests, "cache hits": r.cache_hits,
            "tokens in/out": f"{r.tokens_in}/{r.tokens_out}", "seconds": round(r.ms / 1000, 1),
            "why not ok": r.error_kind,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Timeline of one run")
    ordered = sorted(runs, key=lambda r: r.started, reverse=True)
    labels = [f"{r.case} · {_local_time(r)} · {r.status}" for r in ordered]
    run = ordered[labels.index(st.selectbox("Run", labels))]
    st.dataframe(pd.DataFrame([{
        "time (UTC)": e.get("ts", "")[11:19], "step": e.get("event", ""),
        "seconds": round(e["ms"] / 1000, 2) if isinstance(e.get("ms"), (int, float)) else None,
        "details": runstats.describe(e),
    } for e in run.events]), hide_index=True, width="stretch")
    if not run.finished:
        st.warning("This run has no end event: it crashed or was stopped.")
    sent = [e for e in run.events if e.get("event") == "llm_request"]
    with st.expander(f"What was sent to the AI in this run ({len(sent)} request(s); cache hits send nothing)"):
        for i, e in enumerate(sent, 1):
            st.caption(f"Request {i}")
            for m in e.get("messages", []):
                st.code(f"[{m.get('role')}]\n{m.get('content', '')}", language="text")
    st.caption(f"Read from `{root.relative_to(ROOT)}` on this computer. Nothing here is sent anywhere.")


if page == "runs":
    st.subheader("📊 Runs")
    render_runs(runs_every, runs_fake, runs_day)
else:
    page_analysis, page_map = st.tabs(["Analysis", "Database map"])
    with page_analysis:
        render_analysis()
    with page_map:
        render_map()
    st.html(TAB_LAYOUT_JS, unsafe_allow_javascript=True)  # fixed script, no user or AI input
    if run and "jump" in st.session_state:  # only a counter goes in, so each new analysis jumps once
        st.html(JUMP_TO_REPORT_JS.replace("__RUN__", str(int(st.session_state["jump"]))),
                unsafe_allow_javascript=True)
