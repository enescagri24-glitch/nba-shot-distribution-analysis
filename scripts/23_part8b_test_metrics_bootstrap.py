"""Step 23 (Part 8B) - Test metrics, paired game-level bootstrap and figures, computed ONLY from the frozen test predictions.

AI-assisted code (Claude Code, Anthropic), written under the author's direction - see the repository README (AI use and contributions).

Input : data/processed/part8b_test_predictions.csv (frozen; written once by step 22), tables/part8b_training_reference.csv,
        tables/part8a_performance.csv (out-of-fold results for the CV-vs-test comparison)
Output: tables/part8b_test_performance.csv, part8b_test_comparisons.csv, part8b_cv_vs_test.csv, part8b_bootstrap_summary.csv,
        part8b_metric_checks.csv; data/processed/part8b_bootstrap_deltas.csv (10 000 replicate differences);
        figures/fig19_cv_vs_test_rmse, fig20_bootstrap_delta_rmse (PNG 300 DPI + PDF)

Usage : python scripts/23_part8b_test_metrics_bootstrap.py --self-test   # synthetic checks only (no test data read)
        python scripts/23_part8b_test_metrics_bootstrap.py

No model is fitted or changed here. Rules: Part 8B pre-test lock record (the internal research log (not published)).
"""
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T, F, P = ROOT / "tables", ROOT / "figures", ROOT / "data/processed"
MODELS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
NAME = {"M0": "M0 Context OLS", "M1": "M1 Full OLS", "M2": "M2 Filtered OLS", "M3": "M3 PCR (OLS)", "M4": "M4 Ridge", "M5": "M5 Lasso", "M6": "M6 Elastic Net"}
B, SEED, PRACTICAL = 10_000, 411, 0.10
checks = []


def record_check(name, ok, detail=""):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})


def metrics(y, p, y_train_mean):
    """RMSE, MAE, test-mean R2 (conventional) and training-mean R2 (predictive benchmark)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    sse = np.sum((y - p) ** 2)
    return dict(rmse=float(np.sqrt(sse / len(y))), mae=float(np.mean(np.abs(y - p))),
                r2_test_mean=float(1 - sse / np.sum((y - y.mean()) ** 2)), r2_train_mean=float(1 - sse / np.sum((y - y_train_mean) ** 2)))


def game_bootstrap_delta(sq_err_a, sq_err_b, game_codes, n_rep, seed):
    """Paired game-level bootstrap of RMSE(a) - RMSE(b). Every sampled game contributes all of its rows, once per draw."""
    n_games = game_codes.max() + 1
    sse_game_a = np.bincount(game_codes, weights=sq_err_a, minlength=n_games)
    sse_game_b = np.bincount(game_codes, weights=sq_err_b, minlength=n_games)
    rows_game = np.bincount(game_codes, minlength=n_games)
    draws = np.random.default_rng(seed).integers(0, n_games, size=(n_rep, n_games))
    counts = np.zeros((n_rep, n_games))
    np.add.at(counts, (np.repeat(np.arange(n_rep), n_games), draws.ravel()), 1)     # multiplicity of each game in each replicate
    n_rows = counts @ rows_game
    delta = np.sqrt(counts @ sse_game_a / n_rows) - np.sqrt(counts @ sse_game_b / n_rows)
    return delta, draws, n_rows


def naive_bootstrap_delta(y, pa, pb, game_ids, draws_row, unique_games):
    """Slow reference: physically duplicate the rows of every sampled game, then compute both RMSEs."""
    rows = np.concatenate([np.flatnonzero(game_ids == unique_games[g]) for g in draws_row])
    return np.sqrt(np.mean((y[rows] - pa[rows]) ** 2)) - np.sqrt(np.mean((y[rows] - pb[rows]) ** 2))


# =================================================================== synthetic self-tests (run before the test set is opened)
m = metrics([1, 2, 3, 4], [1, 3, 3, 6], y_train_mean=2.0)
record_check("self-test: metrics on a hand-computed example", np.isclose(m["rmse"], np.sqrt(5 / 4)) and np.isclose(m["mae"], 0.75)
             and np.isclose(m["r2_test_mean"], 0.0) and np.isclose(m["r2_train_mean"], 1 - 5 / 6), m)
rng = np.random.default_rng(1)
syn_games = np.repeat(np.arange(30), 2).astype(str)
syn_y, syn_a, syn_b = rng.normal(110, 11, 60), rng.normal(110, 3, 60), rng.normal(110, 3, 60)
codes, uniq = pd.factorize(syn_games)
d_fast, d_draws, d_rows = game_bootstrap_delta((syn_y - syn_a) ** 2, (syn_y - syn_b) ** 2, codes, 200, 7)
d_slow = np.array([naive_bootstrap_delta(syn_y, syn_a, syn_b, syn_games, d_draws[i], np.asarray(uniq)) for i in range(200)])
record_check("self-test: vectorized game bootstrap = explicit row duplication (200 replicates)", np.allclose(d_fast, d_slow, atol=1e-12))
record_check("self-test: every replicate has 2 x n_games rows (multiplicities preserved)", bool((d_rows == 60).all()))
syn_dup = np.array([0] * 30)                                                  # one game drawn 30 times -> RMSE of that game's 2 rows
dd = np.sqrt(np.mean(((syn_y - syn_a)[:2]) ** 2)) - np.sqrt(np.mean(((syn_y - syn_b)[:2]) ** 2))
record_check("self-test: a game drawn repeatedly is weighted by its multiplicity", np.isclose(naive_bootstrap_delta(syn_y, syn_a, syn_b, syn_games, syn_dup, np.asarray(uniq)), dd))
if "--self-test" in sys.argv:
    print(pd.DataFrame(checks).to_string(index=False))
    sys.exit(1 if any(c["status"] == "FAIL" for c in checks) else 0)

# =================================================================== frozen test predictions
ref = pd.read_csv(T / "part8b_training_reference.csv").set_index("item").value
pred_file = P / "part8b_test_predictions.csv"
record_check("frozen predictions unchanged since step 22 (SHA-256)", hashlib.sha256(pred_file.read_bytes()).hexdigest() == ref["SHA-256 of part8b_test_predictions.csv"])
test = pd.read_csv(pred_file, dtype={"game_id": str})
y = test.est_ortg.to_numpy(float)
y_train_mean = float(ref["training mean of est_ortg (1942 rows)"])
record_check("486 test rows, 243 games, 2 rows per game, one finite prediction per model", len(test) == 486 and test.game_id.nunique() == 243
             and test.groupby("game_id").size().eq(2).all() and np.isfinite(test[[f"pred_{m}" for m in MODELS]].to_numpy()).all())

perf = pd.DataFrame([dict(model=m, name=NAME[m], **metrics(y, test[f"pred_{m}"], y_train_mean)) for m in MODELS])
perf["rank_test_rmse"] = perf.rmse.rank(method="min").astype(int)
perf.to_csv(T / "part8b_test_performance.csv", index=False)
PT = perf.set_index("model")

# independent arithmetic verification
for mdl in MODELS:
    e = y - test[f"pred_{mdl}"].to_numpy()
    alt_rmse = np.linalg.norm(e) / np.sqrt(len(e))
    alt_r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    record_check(f"{mdl}: RMSE and R2 recomputed with alternative formulas", np.isclose(alt_rmse, PT.at[mdl, "rmse"], atol=1e-12) and np.isclose(alt_r2, PT.at[mdl, "r2_test_mean"], atol=1e-12))


def compare(label, base, alt):
    return dict(comparison=label, base=base, alternative=alt, rmse_base=PT.at[base, "rmse"], rmse_alt=PT.at[alt, "rmse"],
                delta_rmse_base_minus_alt=PT.at[base, "rmse"] - PT.at[alt, "rmse"],
                relative_rmse_improvement_pct=100 * (PT.at[base, "rmse"] - PT.at[alt, "rmse"]) / PT.at[base, "rmse"],
                delta_mae_base_minus_alt=PT.at[base, "mae"] - PT.at[alt, "mae"],
                delta_r2_test_mean_alt_minus_base=PT.at[alt, "r2_test_mean"] - PT.at[base, "r2_test_mean"],
                delta_r2_train_mean_alt_minus_base=PT.at[alt, "r2_train_mean"] - PT.at[base, "r2_train_mean"])


comp = pd.DataFrame([compare("M1 vs M0 (primary, RQ2)", "M0", "M1")]
                    + [compare(f"{m} vs M1", "M1", m) for m in ["M2", "M3", "M4", "M5", "M6"]]
                    + [compare("M6 vs M4", "M4", "M6")]
                    + [compare(f"{m} vs M0", "M0", m) for m in ["M2", "M3", "M4", "M5", "M6"]])
d_obs = float(comp.delta_rmse_base_minus_alt.iloc[0])
comp["prespecified_reading"] = ""
comp.loc[0, "prespecified_reading"] = ("test Delta RMSE >= 0.10: improvement exceeds the practical reference" if d_obs >= PRACTICAL else
                                       "0 < test Delta RMSE < 0.10: positive but below the practical reference" if d_obs > 0 else
                                       "test Delta RMSE <= 0: no improvement on the test set")
comp.to_csv(T / "part8b_test_comparisons.csv", index=False)

# CV (Part 8A pooled out-of-fold) versus held-out test
oof = pd.read_csv(T / "part8a_performance.csv").set_index("model")
cvt = pd.DataFrame([dict(model=m, name=NAME[m], oof_rmse=oof.at[m, "pooled_rmse"], test_rmse=PT.at[m, "rmse"], oof_mae=oof.at[m, "pooled_mae"], test_mae=PT.at[m, "mae"],
                         oof_r2=oof.at[m, "pooled_r2"], test_r2_test_mean=PT.at[m, "r2_test_mean"], test_r2_train_mean=PT.at[m, "r2_train_mean"],
                         test_minus_oof_rmse=PT.at[m, "rmse"] - oof.at[m, "pooled_rmse"], oof_rank=int(oof.at[m, "rank_pooled_rmse"]),
                         test_rank=int(PT.at[m, "rank_test_rmse"])) for m in MODELS])
cvt.to_csv(T / "part8b_cv_vs_test.csv", index=False)
record_check("OOF values copied exactly from Part 8A (M0, M1)", np.isclose(cvt.oof_rmse.iloc[0], 11.31823145, atol=1e-8) and np.isclose(cvt.oof_rmse.iloc[1], 11.29380897, atol=1e-8))

# =================================================================== paired game-level bootstrap (M0 vs M1, frozen predictions)
codes, uniq_games = pd.factorize(test.game_id)
sq0, sq1 = (y - test.pred_M0.to_numpy()) ** 2, (y - test.pred_M1.to_numpy()) ** 2
deltas, draws, n_rows = game_bootstrap_delta(sq0, sq1, codes, B, SEED)
lo, hi = np.percentile(deltas, [2.5, 97.5])
boot = pd.DataFrame([("observed Delta RMSE (M0 - M1)", d_obs), ("bootstrap mean", deltas.mean()), ("bootstrap SD", deltas.std(ddof=1)),
                     ("95% percentile interval: lower (2.5%)", lo), ("95% percentile interval: upper (97.5%)", hi),
                     ("finite replicates", int(np.isfinite(deltas).sum())), ("replicates (B)", B), ("seed (numpy default_rng)", SEED),
                     ("games resampled per replicate", len(uniq_games)), ("rows per replicate", float(n_rows[0])),
                     ("interval includes 0", bool(lo <= 0 <= hi)), ("interval includes 0.10", bool(lo <= PRACTICAL <= hi)),
                     ("upper limit below 0.10", bool(hi < PRACTICAL))], columns=["quantity", "value"])
boot.to_csv(T / "part8b_bootstrap_summary.csv", index=False)
pd.DataFrame({"replicate": np.arange(1, B + 1), "delta_rmse_M0_minus_M1": deltas}).to_csv(P / "part8b_bootstrap_deltas.csv", index=False)
record_check("bootstrap: exactly 10000 finite replicates", int(np.isfinite(deltas).sum()) == B)
record_check("bootstrap: every replicate has 486 rows (243 games x 2, multiplicities kept)", bool((n_rows == 486).all()))
slow = np.array([naive_bootstrap_delta(y, test.pred_M0.to_numpy(), test.pred_M1.to_numpy(), test.game_id.to_numpy(), draws[i], np.asarray(uniq_games)) for i in range(25)])
record_check("bootstrap: first 25 replicates equal the explicit row-duplication computation", np.allclose(slow, deltas[:25], atol=1e-12))
record_check("bootstrap reproducible with seed 411", np.allclose(game_bootstrap_delta(sq0, sq1, codes, 50, SEED)[0], deltas[:50]))

# =================================================================== figures
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.5})
ypos = np.arange(len(MODELS))[::-1]
ax[0].barh(ypos + 0.2, cvt.oof_rmse, height=0.38, color="#9aa7b4", label="CV (out-of-fold, training, n = 1,942)")
ax[0].barh(ypos - 0.2, cvt.test_rmse, height=0.38, color="#0e7c86", label="held-out test (n = 486)")
for yv, r in zip(ypos, cvt.itertuples()):
    ax[0].text(0.3, yv + 0.2, f"{r.oof_rmse:.3f}", va="center", fontsize=7.5, color="black")
    ax[0].text(0.3, yv - 0.2, f"{r.test_rmse:.3f}", va="center", fontsize=7.5, color="white", fontweight="bold")
ax[0].set_yticks(ypos, [NAME[m] for m in MODELS])
ax[0].set_xlabel("RMSE (ORtg points per 100 possessions)")
ax[0].set_title("(a) CV and held-out test RMSE")
ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
oof_d = cvt.oof_rmse.iloc[0] - cvt.oof_rmse
test_d = cvt.test_rmse.iloc[0] - cvt.test_rmse
ax[1].axvspan(-PRACTICAL, PRACTICAL, color="#f3e3bf", alpha=0.6, label="±0.10 practical reference")
ax[1].scatter(oof_d[1:], ypos[1:] + 0.12, color="#9aa7b4", s=35, marker="o", label="CV (out-of-fold)")
ax[1].scatter(test_d[1:], ypos[1:] - 0.12, color="#0e7c86", s=40, marker="D", label="held-out test")
ax[1].axvline(0, color="black", lw=0.8)
ax[1].set_yticks(ypos[1:], [NAME[m] for m in MODELS[1:]])
ax[1].set_xticks([-0.10, -0.05, 0, 0.05, 0.10])
ax[1].set_xlabel("RMSE(M0) − RMSE(model), ORtg points (positive = better than M0)")
ax[1].set_title("(b) Difference from the context-only baseline M0")
ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
fig.savefig(F / "fig19_cv_vs_test_rmse.png", dpi=300, bbox_inches="tight")
fig.savefig(F / "fig19_cv_vs_test_rmse.pdf", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.hist(deltas, bins=60, color="#0e7c86", alpha=0.75)
for x, lab, col, ls in [(d_obs, f"observed Δ = {d_obs:+.3f}", "black", "-"), (lo, f"2.5% = {lo:+.3f}", "#5b3f86", "--"), (hi, f"97.5% = {hi:+.3f}", "#5b3f86", "--"),
                        (0, "0 (no difference)", "grey", ":"), (PRACTICAL, "0.10 practical reference", "#b7791f", "-.")]:
    ax.axvline(x, color=col, ls=ls, lw=1.4, label=lab)
ax.set_xlabel("Bootstrap Δ RMSE = RMSE(M0) − RMSE(M1), ORtg points (positive = shot block helps)")
ax.set_ylabel("Number of bootstrap replicates")
ax.set_title(f"Paired game-level bootstrap of the test Δ RMSE (B = {B:,}, 243 games resampled)")
ax.legend(fontsize=7, loc="upper left")
fig.text(0.01, -0.04, "Approximate, descriptive and conditional on the fitted models; repeated-franchise dependence, training-sample and selection uncertainty are not included.", fontsize=7)
fig.savefig(F / "fig20_bootstrap_delta_rmse.png", dpi=300, bbox_inches="tight")
fig.savefig(F / "fig20_bootstrap_delta_rmse.pdf", bbox_inches="tight")
plt.close(fig)

chk = pd.DataFrame(checks)
chk.to_csv(T / "part8b_metric_checks.csv", index=False)
print(cvt.round(4).to_string(index=False))
print(comp[["comparison", "delta_rmse_base_minus_alt", "relative_rmse_improvement_pct", "delta_mae_base_minus_alt", "delta_r2_test_mean_alt_minus_base", "prespecified_reading"]].round(4).to_string(index=False))
print(boot.to_string(index=False))
print(chk.status.value_counts().to_dict())
print(chk[chk.status != "PASS"].to_string(index=False))
