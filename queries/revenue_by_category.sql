-- Report: monthly revenue per film category
SELECT
    c.name                              AS category,
    date_trunc('month', p.payment_date) AS month,
    sum(p.amount)                       AS revenue
FROM payment p
JOIN rental r         ON r.rental_id = p.rental_id
JOIN inventory i      ON i.inventory_id = r.inventory_id
JOIN film_category fc ON fc.film_id = i.film_id
JOIN category c       ON c.category_id = fc.category_id
GROUP BY 1, 2
ORDER BY 2, 3 DESC;
