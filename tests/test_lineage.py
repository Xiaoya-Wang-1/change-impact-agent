"""Lineage tests on a small Pagila-like schema (no database needed)."""

import pytest

from cia.baselines import lineage_only
from cia.lineage import ChangedObject, LineageGraph, changed_objects, column_dependencies, to_mermaid
from cia.models import Category, TestCase

SCHEMA = {
    "public": {
        "customer": {"customer_id": "int", "first_name": "text", "last_name": "text", "address_id": "int", "email": "text"},
        "address": {"address_id": "int", "address": "text", "phone": "text", "postal_code": "text"},
        "film": {"film_id": "int", "title": "text", "rental_rate": "numeric", "replacement_cost": "numeric"},
        "actor": {"actor_id": "int", "first_name": "text", "last_name": "text"},
        "film_actor": {"actor_id": "int", "film_id": "int"},
        # views also need their output columns here
        "customer_list": {"id": "int", "name": "text", "phone": "text"},
        "vip_phones": {"id": "int", "phone": "text"},
        "actor_info": {"actor_id": "int", "first_name": "text", "film_count": "int"},
    }
}
VIEWS = {
    "public.customer_list": """
        SELECT cu.customer_id AS id, cu.first_name || ' ' || cu.last_name AS name, a.phone
        FROM customer cu JOIN address a ON cu.address_id = a.address_id""",
    "public.vip_phones": "SELECT id, phone FROM customer_list WHERE id < 10",
    "public.actor_info": """
        SELECT a.actor_id, a.first_name,
               (SELECT count(*) FROM film_actor fa WHERE fa.actor_id = a.actor_id) AS film_count
        FROM actor a""",
}
QUERIES = {
    "query:replacement_value": """
        WITH f AS (SELECT film_id, replacement_cost FROM film)
        SELECT sum(replacement_cost) FROM f""",
}


@pytest.fixture
def graph() -> LineageGraph:
    return LineageGraph.build(SCHEMA, VIEWS, QUERIES)


def test_join_and_alias():
    deps = column_dependencies(VIEWS["public.customer_list"], SCHEMA)
    assert deps == {
        "public.customer.customer_id", "public.customer.first_name", "public.customer.last_name",
        "public.customer.address_id", "public.address.address_id", "public.address.phone",
    }


def test_correlated_subquery():
    deps = column_dependencies(VIEWS["public.actor_info"], SCHEMA)
    assert {"public.film_actor.actor_id", "public.actor.actor_id"} <= deps


def test_select_star_expands():
    deps = column_dependencies("SELECT * FROM address", SCHEMA)
    assert "public.address.postal_code" in deps


def test_cte_resolves_to_base_table():
    assert column_dependencies(QUERIES["query:replacement_value"], SCHEMA) == {
        "public.film.film_id", "public.film.replacement_cost",
    }


def test_downstream_follows_view_chain(graph):
    impacts = {i.name: i.depth for i in graph.downstream("address.phone")}
    assert impacts == {"public.customer_list": 1, "public.vip_phones": 2}


def test_downstream_of_table_and_unused_column(graph):
    assert {i.name for i in graph.downstream("customer")} == {"public.customer_list", "public.vip_phones"}
    assert graph.downstream("customer.email") == []


def test_downstream_reaches_project_queries(graph):
    assert [i.name for i in graph.downstream("film.replacement_cost")] == ["query:replacement_value"]


def test_features(graph):
    assert graph.features("address.phone") == {"n_dependents": 2, "n_direct_dependents": 1, "max_depth": 2}


def test_resolve_unknown(graph):
    with pytest.raises(KeyError):
        graph.downstream("nope.nothing")


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("ALTER TABLE address DROP COLUMN phone;", [ChangedObject("public.address.phone", "drop_column")]),
        ("ALTER TABLE public.film ALTER COLUMN replacement_cost TYPE integer;",
         [ChangedObject("public.film.replacement_cost", "alter_column")]),
        ('ALTER TABLE "customer" RENAME COLUMN email TO email_address',
         [ChangedObject("public.customer.email", "rename_column")]),
        ("ALTER TABLE customer ADD COLUMN loyalty_tier text;", [ChangedObject("public.customer", "add_column")]),
        ("ALTER TABLE rental_big ADD CONSTRAINT c CHECK (amount >= 0);",
         [ChangedObject("public.rental_big", "add_constraint")]),
        ("ALTER TABLE film DROP CONSTRAINT film_pkey;", [ChangedObject("public.film", "alter_table")]),
        ("ALTER TABLE film ALTER COLUMN rental_rate TYPE numeric(6,2), DROP COLUMN title;",
         [ChangedObject("public.film.rental_rate", "alter_column"), ChangedObject("public.film.title", "drop_column")]),
        ("DROP TABLE IF EXISTS actor CASCADE;", [ChangedObject("public.actor", "drop_table")]),
        ("CREATE INDEX idx ON rental_big (customer_id);", [ChangedObject("public.rental_big", "create_index")]),
        # data changes: UPDATE -> the columns it sets; DELETE / INSERT / TRUNCATE -> the table
        ("UPDATE inventory SET store_id = 1 WHERE store_id = 2;",
         [ChangedObject("public.inventory.store_id", "update_column")]),
        ("UPDATE customer AS c SET activebool = false, email = lower(email) WHERE c.store_id = 2",
         [ChangedObject("public.customer.activebool", "update_column"),
          ChangedObject("public.customer.email", "update_column")]),
        ("UPDATE film SET (length, rating) = (1, 'G')",
         [ChangedObject("public.film.length", "update_column"), ChangedObject("public.film.rating", "update_column")]),
        ('UPDATE public."film" SET "title" = upper(title)', [ChangedObject("public.film.title", "update_column")]),
        ("DELETE FROM film_category WHERE category_id = 1;", [ChangedObject("public.film_category", "delete_rows")]),
        ("INSERT INTO category (name) VALUES ('x');", [ChangedObject("public.category", "insert_rows")]),
        ("TRUNCATE TABLE ONLY rental_big, film_actor RESTART IDENTITY CASCADE",
         [ChangedObject("public.rental_big", "truncate"), ChangedObject("public.film_actor", "truncate")]),
        ("-- just a comment\n", []),
    ],
)
def test_changed_objects(sql, expected):
    assert changed_objects(sql) == expected


def _case(migration: str, category: Category = Category.SAFE) -> TestCase:
    return TestCase(id="t", database="pagila", migration=migration, category=category)


def test_lineage_only_flags_everything_downstream(graph):
    report = lineage_only.run(_case("ALTER TABLE address DROP COLUMN phone;"), graph)
    assert report.category == Category.HARD_BREAK
    assert set(report.affected) == {"public.customer_list", "public.vip_phones"}


def test_lineage_only_false_alarm_on_add_column(graph):
    # the "connected but safe" case a plain dependency tool gets wrong
    report = lineage_only.run(_case("ALTER TABLE customer ADD COLUMN loyalty_tier text;"), graph)
    assert report.category == Category.HARD_BREAK


def test_lineage_only_misses_unconnected_lock_risk(graph):
    report = lineage_only.run(_case("ALTER TABLE rental_big ADD CONSTRAINT c CHECK (amount >= 0);"), graph)
    assert report.category == Category.SAFE


def test_mermaid(graph):
    plain = to_mermaid(graph, "address.phone")
    assert plain.startswith("flowchart LR")
    assert "public_address_phone --> public_customer_list" in plain
    assert "public_customer_list --> public_vip_phones" in plain

    colored = to_mermaid(graph, "address.phone", {"public.customer_list": Category.HARD_BREAK})
    assert "class public_customer_list hard_break" in colored


def test_overview_collapses_columns(graph):
    from cia.lineage.diagram import overview_mermaid

    src = overview_mermaid(graph)
    assert "public_address --> public_customer_list" in src
    assert "public_customer_list --> public_vip_phones" in src
    assert "public_film --> query_replacement_value" in src


def test_markdown_export(graph):
    from cia.lineage import export

    md = export.impact_markdown(graph, ["address.phone"])
    assert "```mermaid" in md and "| 1 | view | `customer_list` | address.phone |" in md
    assert "(through another view)" in md  # vip_phones reaches phone via customer_list

    overview = export.overview_markdown(graph)
    assert "# Dependency map overview" in overview and "| view | `customer_list` |" in overview


def test_lineage_only_now_sees_data_changes(graph):
    # before, a DELETE had no target, so the baseline called it safe without looking
    report = lineage_only.run(_case("DELETE FROM address WHERE address_id = 1;"), graph)
    assert report.category == Category.HARD_BREAK
    assert set(report.affected) == {"public.customer_list", "public.vip_phones"}
    report = lineage_only.run(_case("UPDATE customer SET email = lower(email);"), graph)
    assert report.category == Category.SAFE  # no view reads customer.email
