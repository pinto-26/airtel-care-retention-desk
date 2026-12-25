

-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY
    monthly_charges_inr DESC,
    subscriber_id ASC
LIMIT 10 OFFSET 5;


-- name: q02_plan_summary
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscriber_count,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_monthly_charges,
    ROUND(
        100.0 * SUM(s.churned) / COUNT(s.subscriber_id),
        2
    ) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY
    p.plan_id;



-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscriber_count
FROM plans AS p
LEFT JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY
    p.plan_id;


-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name,
    a.city
FROM agents AS a
LEFT JOIN tickets AS t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;




-- name: q05_set_operations

WITH billing AS (

    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
)

SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        UNION ALL
        SELECT subscriber_id FROM router
    )) AS n_union_all,

    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        UNION
        SELECT subscriber_id FROM router
    )) AS n_union,

    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        INTERSECT
        SELECT subscriber_id FROM router
    )) AS n_intersect,

    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        EXCEPT
        SELECT subscriber_id FROM router
    )) AS n_billing_only;






-- name: q06_slow_billing_subscribers

WITH subscriber_billing AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
overall_billing AS (
    SELECT AVG(resolution_hours) AS overall_avg
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
)
SELECT
    sb.subscriber_id,
    sb.n_tickets,
    ROUND(sb.avg_hours, 1) AS avg_hours
FROM subscriber_billing AS sb
WHERE sb.avg_hours > (
    SELECT overall_avg
    FROM overall_billing
)
ORDER BY
    sb.avg_hours DESC,
    sb.subscriber_id
LIMIT 5;




-- name: q07_top_per_city

WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        ROUND(
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ), 2
        ) AS city_avg_charges_inr

    FROM subscribers
)
SELECT *
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;



-- name: q08_usage_trend

WITH monthly AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb

    FROM monthly_usage
),
october AS (
    SELECT *
    FROM monthly
    WHERE month = '2026-10'
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    previous_month_usage AS usage_sep_gb,

    ROUND(
        100.0 * (data_gb - previous_month_usage)
        / NULLIF(previous_month_usage, 0),
        2
    ) AS usage_change_pct,

    ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb

FROM october
ORDER BY subscriber_id;

-- name: q09_features

WITH ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS tickets_90d,
        AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),

high_priority_summary AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),

monthly_trends AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb

    FROM monthly_usage
),

october_usage AS (
    SELECT
        subscriber_id,

        ROUND(
            100.0 * (data_gb - previous_month_usage)
            / NULLIF(previous_month_usage, 0),
            2
        ) AS usage_change_pct,

        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb

    FROM monthly_trends
    WHERE month = '2026-10'
)

SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ts.tickets_90d,
    ROUND(ts.avg_resolution_hours, 2) AS avg_resolution_hours,
    hp.high_priority_tickets,
    ou.usage_change_pct,
    ou.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned

FROM subscribers AS s

INNER JOIN plans AS p
    ON s.plan_id = p.plan_id

LEFT JOIN ticket_summary AS ts
    ON s.subscriber_id = ts.subscriber_id

LEFT JOIN high_priority_summary AS hp
    ON s.subscriber_id = hp.subscriber_id

LEFT JOIN october_usage AS ou
    ON s.subscriber_id = ou.subscriber_id

ORDER BY s.subscriber_id;
