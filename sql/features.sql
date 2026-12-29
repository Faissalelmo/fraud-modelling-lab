-- One query, run unchanged by DuckDB (local) and BigQuery (cloud). {src} is the only placeholder.
-- Input: txn_id, t (seconds since 1970, integer), card, merchant, category, amount.
-- Every window ends at "1 PRECEDING" second: a payment never sees itself, nor anything later.
-- Known labels are not used: in real life they arrive days later.
WITH base AS (
  SELECT txn_id, t, card, merchant, category, amount,
         MOD(DIV(t, 3600), 24) AS hour,
         MOD(DIV(t, 86400) + 3, 7) AS weekday,  -- 0 = Monday
         CASE WHEN MOD(DIV(t, 3600), 24) >= 22 OR MOD(DIV(t, 3600), 24) < 4 THEN 1 ELSE 0 END AS night
  FROM {src}
)
SELECT
  txn_id, t, card, category, amount, hour, weekday, night,
  COUNT(*)    OVER (PARTITION BY card ORDER BY t RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING)     AS card_n_1h,
  COUNT(*)    OVER d1                                                                              AS card_n_24h,
  COALESCE(SUM(amount) OVER d1, 0)                                                                 AS card_sum_24h,
  MAX(amount) OVER d1                                                                              AS card_max_24h,
  COUNT(*)    OVER d7                                                                              AS card_n_7d,
  COUNT(*)    OVER d30                                                                             AS card_n_30d,
  AVG(amount) OVER d30                                                                             AS card_avg_30d,
  AVG(night)  OVER d30                                                                             AS card_night_share_30d,
  t - MAX(t)  OVER d30                                                                             AS secs_since_prev,
  COUNT(*)    OVER cat30                                                                           AS card_cat_n_30d,
  AVG(amount) OVER cat30                                                                           AS card_cat_avg_30d,
  amount / AVG(amount) OVER d30                                                                    AS amount_vs_card,
  amount / AVG(amount) OVER cat30                                                                  AS amount_vs_card_cat,
  COUNT(*)    OVER (PARTITION BY card, merchant ORDER BY t RANGE BETWEEN 7776000 PRECEDING AND 1 PRECEDING) AS card_merchant_n_90d,
  COUNT(*)    OVER m1                                                                              AS merchant_n_24h,
  AVG(amount) OVER m7                                                                              AS merchant_avg_7d
FROM base
WINDOW
  d1    AS (PARTITION BY card ORDER BY t RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
  d7    AS (PARTITION BY card ORDER BY t RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING),
  d30   AS (PARTITION BY card ORDER BY t RANGE BETWEEN 2592000 PRECEDING AND 1 PRECEDING),
  cat30 AS (PARTITION BY card, category ORDER BY t RANGE BETWEEN 2592000 PRECEDING AND 1 PRECEDING),
  m1    AS (PARTITION BY merchant ORDER BY t RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
  m7    AS (PARTITION BY merchant ORDER BY t RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING)
