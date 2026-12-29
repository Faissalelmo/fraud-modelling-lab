"""Figures and docs/overview.svg, drawn only from reports/*.json."""
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
R = json.loads((ROOT / "reports" / "test.json").read_text())
REAL = json.loads((ROOT / "reports" / "real_data.json").read_text())
T, D = R["test"], R["drift"]
BLUE, GRAY, INK, MUTED = "#2a78d6", "#a8a7a1", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.edgecolor": "#c3c2b7", "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.titlesize": 11})


def hbars(ax, labels, values, fmt, title, colors):
    b = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.55)
    ax.bar_label(b, [fmt(v) for v in values[::-1]], padding=4, color=INK)
    ax.set_title(title); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
    ax.set_xlim(0, max(values) * 1.2)


def results():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    names = ["rules", "logistic", "xgboost"]
    hbars(a, ["Rules", "Logistic regression", "XGBoost"], [T[n]["cost"] for n in names], lambda v: f"${v:,.0f}",
          "Cost of fraud on the test period (missed fraud + $5 per alert)", [GRAY, GRAY, BLUE])
    rel = R["reliability"]
    b.plot([0, 1], [0, 1], color="#c3c2b7", lw=1)
    b.plot([r["predicted"] for r in rel], [r["observed"] for r in rel], "o", ms=8, color=BLUE, mec="white", mew=1.5)
    b.set(title="Calibration: predicted vs observed fraud", xlabel="Predicted probability (10 groups above 0.1%)", ylabel="Observed share of fraud")
    fig.tight_layout(); fig.savefig(DOCS / "results.png", dpi=150); plt.close(fig)


NAMES = {"unchanged": "Unchanged", "daytime": "Frauds moved to daytime", "smaller_amounts": "Amounts cut by 70%",
         "daytime_and_smaller": "Both"}


def drift():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    lab = list(NAMES.values())
    hbars(a, lab, [100 * D[k]["recall"] for k in NAMES], lambda v: f"{v:.0f}%", "Frauds caught by the frozen model", [BLUE] * 4)
    b.barh(lab[::-1], [D[k]["max_feature_psi"] for k in NAMES][::-1], color=GRAY, height=0.55)
    for i, k in enumerate(list(NAMES)[::-1]):
        b.text(D[k]["max_feature_psi"] + 0.004, i, f"{D[k]['max_feature_psi']:.2f}", va="center")
    b.axvline(0.25, color=MUTED, lw=1, ls="--"); b.text(0.247, 1.5, "usual alarm level: 0.25", ha="right", color=MUTED, fontsize=9)
    b.set_xlim(0, 0.27); b.set_xticks([]); b.spines["bottom"].set_visible(False); b.tick_params(length=0)
    b.set_title("Highest feature PSI (drift monitor)")
    fig.tight_layout(); fig.savefig(DOCS / "drift.png", dpi=150); plt.close(fig)


def card():
    def t(x, y, s, size=14, fill="#d4d4d4", weight=None, anchor=None):
        a = f' text-anchor="{anchor}"' if anchor else ""
        w = f' font-weight="{weight}"' if weight else ""
        return f'<text x="{x}" y="{y}"{a} fill="{fill}" font-size="{size}"{w}>{escape(str(s))}</text>'

    def bars(x0, y0, rows, top):
        for i, (label, v, txt, color) in enumerate(rows):
            y = y0 + i * 38
            o.append(t(x0, y + 15, label, 13.5))
            o.append(f'<rect x="{x0 + 180}" y="{y}" width="230" height="20" rx="5" fill="#1a1a1a"/>')
            o.append(f'<rect x="{x0 + 180}" y="{y}" width="{max(4, round(230 * v / top))}" height="20" rx="5" fill="{color}"/>')
            o.append(t(x0 + 422, y + 15, txt, 14, "#fafafa", 600))

    o = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" '
         'font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif">',
         '<defs><radialGradient id="bg" cx="22%" cy="18%" r="90%"><stop offset="0%" stop-color="#0f1830"/>'
         '<stop offset="45%" stop-color="#0a0a0a"/><stop offset="100%" stop-color="#0a0a0a"/></radialGradient></defs>',
         '<rect width="1200" height="680" fill="url(#bg)"/>',
         '<rect x="40" y="36" width="1120" height="608" rx="18" fill="#111111" stroke="#262626" stroke-width="1.5"/>',
         '<circle cx="74" cy="65" r="6.5" fill="#ff5f57"/><circle cx="98" cy="65" r="6.5" fill="#febc2e"/>'
         '<circle cx="122" cy="65" r="6.5" fill="#28c840"/>',
         t(600, 70, "fraud-modelling-lab", 14, "#8b8b8b", anchor="middle"),
         '<line x1="40" y1="94" x2="1160" y2="94" stroke="#1e1e1e" stroke-width="1.5"/>',
         t(76, 140, "Card Fraud Model, from Features to Acceptance", 28, "#fafafa", 700),
         t(76, 168, f"XGBoost on 1.85M simulated card payments, tested once on the last 4 months "
                    f"({R['periods']['test']['frauds']:,} frauds).", 14, "#a3a3a3")]
    o.append(t(76, 214, "COST OF FRAUD ON THE TEST (MISSED FRAUD + $5 PER ALERT)", 12, "#6b7280", 600))
    bars(76, 236, [(n, T[k]["cost"], f"${T[k]['cost'] / 1000:.0f}k", c) for n, k, c in
                   (("Rules", "rules", "#334155"), ("Logistic regression", "logistic", "#334155"), ("XGBoost", "xgboost", "#3b82f6"))],
         T["rules"]["cost"])
    o.append(t(616, 214, "FRAUDS CAUGHT IF FRAUDSTERS CHANGE (MODEL FROZEN)", 12, "#6b7280", 600))
    bars(616, 236, [(NAMES[k], D[k]["recall"], f"{D[k]['recall']:.0%}", "#3b82f6") for k in NAMES], 1)
    x = REAL["test"]["xgboost"]["auc_pr"]; l = REAL["test"]["logistic"]["auc_pr"]
    passed = sum(a["passed"] for a in R["acceptance"])
    for px, big, small in [(76, f"{T['xgboost']['recall']:.0%} / {T['xgboost']['precision']:.0%}", "recall / precision of alerts"),
                           (338, f"{passed} of {len(R['acceptance'])}", "acceptance criteria, set before"),
                           (600, f"{max(d['max_feature_psi'] for d in D.values()):.2f}", "highest PSI: drift goes unseen"),
                           (862, f"{x:.2f} vs {l:.2f}", "real data, vs logistic: a tie")]:
        o.append(f'<rect x="{px}" y="420" width="248" height="92" rx="12" fill="#0d0d0d" stroke="#2a2a2a"/>')
        o.append(t(px + 18, 462, big, 26, "#3b82f6", 700)); o.append(t(px + 18, 490, small, 12.5, "#a3a3a3"))
    o.append(t(76, 560, "The same SQL builds the features in DuckDB and BigQuery. Every run logged in MLflow.", 13, "#a3a3a3"))
    o.append(t(76, 600, "Simulated payments are easier than real ones; the $5 review cost is an assumption. "
                        "Real data: 284,807 European payments, AUC-PR.", 12.5, "#6b7280"))
    o.append("</svg>")
    (DOCS / "overview.svg").write_text("\n".join(o) + "\n", encoding="utf-8")


results(); drift(); card()
