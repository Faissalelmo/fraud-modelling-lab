"""Every choice fixed before the test period was read."""
SEED = 7
# Time split. A 7-day gap after each period leaves time for fraud labels to arrive, as in real life.
PERIODS = {
    "train": ("2019-02-01", "2020-03-25"),   # January 2019 only fills the 30-day history
    "valid": ("2020-04-01", "2020-05-25"),   # hyperparameters, sampling, features
    "calib": ("2020-06-01", "2020-08-25"),   # calibration and decision threshold
    "test": ("2020-09-01", "2021-01-01"),    # read once
}
REVIEW_COST = 5.0          # assumed cost of one alert (analyst time, customer friction), in dollars
REVIEW_COSTS = [2.0, 5.0, 10.0, 25.0, 50.0]   # sensitivity: 5 is an assumption, not a measured cost

# Acceptance criteria ("recette"), written before the test was run.
ACCEPTANCE = {
    "auc_pr_gain_over_logistic_ci_low": (">", 0.0, "Better than logistic regression, 95% bootstrap interval above 0"),
    "cost_vs_rules": ("<", 1.0, "Total cost lower than the rules' cost"),
    "expected_over_actual_frauds": ("in", (0.8, 1.25), "Calibrated: frauds expected / frauds observed"),
    "worst_month_auc_pr_drop": ("<", 0.10, "No test month more than 0.10 below the whole test"),
    "max_feature_psi": ("<", 0.25, "No model feature with a PSI above 0.25 between training and test"),
    "unseen_cards_auc_pr_drop": ("<", 0.05, "Cards never seen in training: less than 0.05 lost"),
    "score_replay_max_diff": ("<", 1e-6, "Saved model reloaded gives the same scores"),
}
DEVICE = "cuda"            # "cpu" also works: slower, and scores differ slightly
