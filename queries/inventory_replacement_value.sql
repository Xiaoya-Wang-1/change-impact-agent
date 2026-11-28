-- Report: what it would cost to replace every copy in each store
SELECT
    i.store_id,
    count(*)                AS copies,
    sum(f.replacement_cost) AS replacement_value
FROM inventory i
JOIN film f ON f.film_id = i.film_id
GROUP BY i.store_id
ORDER BY i.store_id;
