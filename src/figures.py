"""Figure 1: relative MAE vs seasonal naive per dataset. Figure 2: event-covariate ablation (Pakistan)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from config import TABLES, FIGURES

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"  # palette validated for colour-vision deficiency
TITLE = {"pakistan_ecom": "Pakistan e-commerce, daily", "hm_index": "H&M departments, daily",
         "hm_product": "H&M product groups, daily", "pbs_monthly": "Pakistan PBS exports, monthly"}
ZERO = ["chronos-3-small", "chronos-3-mini", "chronos-2", "timesfm-2.5", "moirai-2.0-small", "chronos-3-large", "timesfm-3.0"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999", "xtick.color": MUTED, "ytick.color": INK})
s = pd.read_csv(TABLES / "summary.csv")

fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))
for ax, d in zip(axes.ravel(), TITLE):
    x = s[(s.dataset == d) & (~s.model.str.contains(r"\+") | (s.model == "chronos-3-small+events"))]
    x = x.sort_values("rel_MAE_vs_snaive", ascending=False); y = np.arange(len(x))
    ax.barh(y, x.rel_MAE_vs_snaive, color=[BLUE if (m in ZERO or "+" in m) else ORANGE for m in x.model],
            height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, x.rel_MAE_vs_snaive):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([m.replace("+events", " + event covariates") for m in x.model])
    ax.axvline(1, color=MUTED, lw=1, ls=":"); ax.set_xlim(0, max(1.35, x.rel_MAE_vs_snaive.max() + 0.12))
    ax.set_title(TITLE[d], fontsize=10, loc="left", color=INK); ax.grid(axis="x", color="#eee"); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_xlabel("Relative MAE vs seasonal naive (geometric mean; lower is better)", color=MUTED)
fig.legend(handles=[Patch(color=BLUE, label="Foundation models (zero-shot)"), Patch(color=ORANGE, label="Classical / naive baselines")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=(0, 0, 1, 0.965)); plt.savefig(FIGURES / "fig1_relative_mae_all_models.png", dpi=150); plt.close()

c = pd.read_csv(TABLES / "covariate_tests_holm.csv")
c = c[c.model.str.startswith("chronos-3-small")].sort_values("pct_change", ascending=False)
fig, ax = plt.subplots(figsize=(8, 3.6)); y = np.arange(len(c))
ax.barh(y, c["pct_change"], color=BLUE, height=0.6, edgecolor="white", linewidth=2)
for yi, v, p in zip(y, c["pct_change"], c["p_holm"]):
    ax.text(v - 0.4, yi, f"{v:.1f}%  (Holm p={p:.3f})", va="center", ha="right", fontsize=8, color=INK)
ax.set_yticks(y); ax.set_yticklabels([m.replace("chronos-3-small+", "+ ").replace("_", " ") for m in c.model])
ax.axvline(0, color=MUTED, lw=1); ax.set_xlim(min(-30, c["pct_change"].min() - 12), 2)
ax.set_xlabel("Change in mean MASE vs Chronos-3-small without covariates (negative = better)", color=MUTED)
ax.set_title("Pakistan e-commerce: value of known-in-advance event covariates", fontsize=10, loc="left", color=INK)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig(FIGURES / "fig2_event_covariates.png", dpi=150); plt.close()
print("figures written")
