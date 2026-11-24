-- Big table for lock / slowdown tests (the "lock_risk" category).
-- Usage: make bigtable ROWS=5000000
-- Shaped like pagila.rental, but standalone (no foreign keys) so it loads fast.
\set ON_ERROR_STOP on
\timing on

DROP TABLE IF EXISTS rental_big;

CREATE TABLE rental_big AS
SELECT
    g::bigint                                                   AS rental_id,
    timestamptz '2022-01-01' + (random() * interval '730 days') AS rental_date,
    (1 + floor(random() * 4581))::int                           AS inventory_id,
    (1 + floor(random() * 599))::int                            AS customer_id,
    CASE WHEN random() < 0.02 THEN NULL
         ELSE timestamptz '2022-01-01' + (random() * interval '740 days')
    END                                                         AS return_date,
    (1 + floor(random() * 2))::int                              AS staff_id,
    round((random() * 10)::numeric, 2)                          AS amount
FROM generate_series(1, :rows) AS g;

ALTER TABLE rental_big ADD PRIMARY KEY (rental_id);
ANALYZE rental_big;

SELECT count(*) AS rows, pg_size_pretty(pg_total_relation_size('rental_big')) AS size FROM rental_big;
