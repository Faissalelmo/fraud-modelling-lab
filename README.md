# Fraud Modelling Lab

A card fraud model taken through the whole cycle: features in SQL, sampling, tuning, calibration, a decision rule
based on cost, a single final test, stability checks and acceptance criteria written in advance. Then two harder
questions: *what happens when fraudsters change their habits?* and *does it hold on real payments?*

Personal project, built with an AI coding assistant. French model note: [docs/note_modele.md](docs/note_modele.md).

## Results on the test period (September to December 2020, read once)

351,054 payments, 1,276 frauds worth $692,595. Main data: **simulated** payments (Sparkov, 1.85M over 2 years).

| | AUC-PR | Frauds caught | Alerts that are fraud | Cost* |
|---|---|---|---|---|
| Rules (limits tuned on validation) | - | 70% | 17% | $56,421 |
| Logistic regression | 0.741 | 81% | 22% | $49,157 |
| **XGBoost** | **0.969** | **96%** | **52%** | **$14,038** |

\* Missed fraud plus $5 per alert. **The $5 is my assumption**; XGBoost stays the cheapest from $2 to $50 per alert.
The AUC-PR gain over logistic regression is +0.20 to +0.27 (95% bootstrap interval, resampling cards).

![Cost and calibration](docs/results.png)

## Three results that matter more than the score

**1. On real payments, XGBoost does not clearly beat logistic regression.** Same method, not re-tuned, on the
284,807 real European payments of the ULB dataset: AUC-PR 0.764 vs 0.739, difference between -0.006 and +0.056, a tie.
Only 38% of the 130 test frauds are caught, and the cost is slightly higher ($7,807 vs $7,615; $19,814 with no control).
The simulator makes fraud much easier to find than it is.

**2. The usual drift monitor misses the drift that matters.** I changed the test frauds, recomputed every feature and kept
the model frozen. If fraudsters cut amounts by 70%, the model catches 29% of frauds instead of 96%; if they also
move to daytime, 8%. The highest feature PSI stays at 0.09, far below the usual 0.25 alarm: frauds are 0.4% of payments, too few to
move a distribution. The alert rate does fall (0.67% to 0.42%), but only confirmed frauds give the real answer.

![Drift](docs/drift.png)

**3. Calibration was not needed.** Platt scaling won on the calibration period, but on the test the raw scores were
slightly better (1,260 frauds expected, against 1,332 after calibration and 1,276 observed). Both are inside the accepted range.

## Other findings

- **History is worth it.** Validation AUC-PR is 0.849 with the payment alone and 0.982 with the card's and merchant's history.
- **Sampling saves time, not quality.** Keeping 30% of genuine payments scores the same as keeping all (0.985 vs 0.982).
- **"Alert if probability x amount > $5" beats one fixed threshold:** $14,038 vs $17,976 on the test.
- **Unseen cards:** 0.961 against 0.963 when the same 195 cards were in training.
- **Weak spots:** recall is 64% on travel and 75% on kids and pets, where frauds are small and rare (22 and 36 in the test).
- **Fraud types:** k-means finds 8 groups (stable: adjusted Rand index of at least 0.90 over 20 resamples). 8 was the most I
  tried and the silhouette was still rising, so the number is not a discovery. Small night-time frauds are caught least (86%).

## Acceptance criteria

Written in [fraudlab/config.py](fraudlab/config.py) and committed before the test was read. **7 of 7 passed.**

| Criterion | Limit | Result |
|---|---|---|
| AUC-PR gain over logistic regression, low end of the interval | > 0 | +0.199 |
| Cost compared with the rules | < 1 | 0.25 |
| Frauds expected / observed | 0.80 to 1.25 | 1.04 |
| Worst month, AUC-PR lost | < 0.10 | 0.017 |
| Highest feature PSI | < 0.25 | 0.09 |
| Unseen cards, AUC-PR lost | < 0.05 | 0.003 |
| Saved model gives the same scores | < 1e-6 | 1.2e-7 |

## Method

- **Features:** 20 numeric features plus the category, in one file, [sql/features.sql](sql/features.sql). Every window stops one second before
  the payment; a test changes everything after a date and checks that no earlier feature moves. Past fraud labels are not used.
- **DuckDB and BigQuery run the same file.** BigQuery computed them in 5.7 s; all
  1,852,394 payments x 20 features were compared with DuckDB: 0 different values ([reports/bigquery.json](reports/bigquery.json)).
- **Time split with 7-day gaps:** training to March 2020, validation April-May, calibration June-August, test September-December.
- **Tuning:** 12 random configurations plus a reference, on validation only, logged in MLflow.

## Reproduce

```bash
uv sync
# data: see data/README.md (two downloads, no account needed)
uv run python scripts/build_features.py
uv run python scripts/tune.py          # NVIDIA GPU; set DEVICE = "cpu" in fraudlab/config.py otherwise (much slower)
uv run python scripts/evaluate.py
uv run python scripts/real_data.py
uv run python scripts/render.py
uv run pytest -q
uv run python scripts/bigquery_features.py <project-id>   # optional, free sandbox is enough
```

## Limitations

- The main data is simulated: 999 cards, fraud mostly at night and at high amounts. Expect far lower scores in real life (see result 1).
- 91 cards contain only fraud, an artefact of the simulator. Without the cards that have only fraud, AUC-PR is 0.964 instead of 0.969.
- The rules are a simple baseline. Two of their three chosen limits sit at the edge of the grid, so better rules probably exist.
- The real data has anonymised columns, no card number and covers 2 days: no history features, no drift study.
- BigQuery ran in the free sandbox. **Vertex AI was not used**, and nothing is deployed.
