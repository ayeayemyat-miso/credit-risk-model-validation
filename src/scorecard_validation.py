"""Validate the scorecard and the challenger, and choose the cut-off.

Run from the project root, after src/build_scorecard.py and src/challenger.py:
    python src/scorecard_validation.py                 # 2014: compare, choose, save the policy
    python src/scorecard_validation.py --final-test    # 2015: one final check of saved choices

The rules were written before the results were seen: docs/validation_plan.md and
docs/scorecard_decisions.md. Writes reports/validation/<sample>/*.csv and models/policy.json.
"""
from hashlib import sha256
import json
import sys
import warnings

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, rankdata

from build_scorecard import MODEL, add_derived, discrimination, score_band_report
from challenger import REPORT_DIR, SETTINGS_FILE, fit_challenger
from scorecard import Scorecard, fit_logistic, probability_of_bad, woe_table
from sql_layer import DB

POLICY = MODEL.with_name("policy.json")
YEARLY_COST = 0.07                 # assumption: 3% funding, 2% running costs, 2% return on capital
COSTS_SHOWN = (0.03, 0.05, 0.07)
COSTS_TESTED = (0.03, 0.04, 0.05, 0.06, 0.065, 0.07, 0.075, 0.08)
HOLDING_MONTHS = 5                 # rough time between the last payment and charge-off
CUTOFFS = range(400, 601, 10)
MIN_SEGMENT = 1000


def load_sample(sample):
    """Application data, outcome and cash flows of one sample."""
    if sample == "final_test" and not POLICY.exists():
        raise RuntimeError("Save the cut-off on 2014 before opening the final test sample.")
    with duckdb.connect(str(DB), read_only=True) as con:
        data = con.execute("""
            SELECT a.*, b.int_rate AS benchmark_int_rate, s.is_bad,
                   o.funded_amnt, o.interest_received, o.net_principal_loss,
                   o.principal_received
            FROM scorecard_sample s
            JOIN loan_application a USING (loan_id)
            JOIN loan_lender_assessment b USING (loan_id)
            JOIN loan_outcome o USING (loan_id)
            WHERE s.sample = ?
            ORDER BY loan_id""", [sample]).df()
    return add_derived(data)


# ---- Ranking power ----

def auc_with_covariance(is_bad, risks):
    """AUC of several models on the same loans, with their covariance (DeLong's method)."""
    is_bad = np.asarray(is_bad, dtype=bool)
    m, n = is_bad.sum(), (~is_bad).sum()
    aucs, from_bad, from_good = [], [], []
    for risk in risks:
        risk = np.asarray(risk, dtype=float)
        everyone = rankdata(risk)
        from_bad.append((everyone[is_bad] - rankdata(risk[is_bad])) / n)
        from_good.append(1 - (everyone[~is_bad] - rankdata(risk[~is_bad])) / m)
        aucs.append(from_bad[-1].mean())
    covariance = np.atleast_2d(np.cov(from_bad)) / m + np.atleast_2d(np.cov(from_good)) / n
    return np.array(aucs), covariance


def compare_models(is_bad, risks):
    """Table of AUC, Gini and KS, and each model's AUC difference from the first model."""
    aucs, covariance = auc_with_covariance(is_bad, risks.values())
    z = norm.ppf(0.975)
    rows = []
    for i, (name, risk) in enumerate(risks.items()):
        error = np.sqrt(covariance[i, i])
        gap = aucs[i] - aucs[0]
        gap_error = np.sqrt(max(covariance[i, i] + covariance[0, 0] - 2 * covariance[0, i], 0))
        rows.append({"model": name} | discrimination(is_bad, risk)
                    | {"auc_low": aucs[i] - z * error, "auc_high": aucs[i] + z * error,
                       "auc_minus_scorecard": gap, "difference_low": gap - z * gap_error,
                       "difference_high": gap + z * gap_error})
    return pd.DataFrame(rows)


# ---- Stability ----

def psi(expected, actual):
    """Population stability index between two sets of counts over the same groups."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    expected, actual = (expected + 0.5) / (expected + 0.5).sum(), (actual + 0.5) / (actual + 0.5).sum()
    return float(((actual - expected) * np.log(actual / expected)).sum())


def score_psi(development_score, score):
    edges = np.unique(np.quantile(development_score, np.arange(0.1, 1, 0.1)))
    groups = len(edges) + 1
    return psi(*(np.bincount(np.searchsorted(edges, s, side="right"), minlength=groups)
                 for s in (development_score, score)))


def input_shift(card, development, data):
    """PSI of each input over the scorecard bins, and the effect on average points."""
    rows = []
    for c in card.characteristics:
        before, after = c.bin_index(development[c.name]), c.bin_index(data[c.name])
        points = np.asarray(c.points)
        rows.append({"variable": c.name,
                     "psi": psi(*(np.bincount(i, minlength=len(points)) for i in (before, after))),
                     "average_points_development": points[before].mean(),
                     "average_points_now": points[after].mean()})
    return pd.DataFrame(rows)


def refit_by_sample(card, data):
    """Coefficients refitted on new loans with the same bins. All should be negative."""
    beta, p = fit_logistic(woe_table(card.characteristics, data), data.is_bad.to_numpy())
    return pd.DataFrame({"variable": [c.name for c in card.characteristics],
                         "coefficient_scorecard": [c.coefficient for c in card.characteristics],
                         "coefficient_refitted": beta[1:], "p_value": p[1:]})


# ---- Calibration ----

def shifted(probability, shift):
    """Move the constant of a model: add `shift` to the log odds of being bad."""
    odds = np.asarray(probability) / (1 - np.asarray(probability)) * np.exp(shift)
    return odds / (1 + odds)


def recalibration_shift(probability, is_bad):
    """Shift that makes the average prediction equal the observed bad rate."""
    target = np.mean(is_bad)
    return float(brentq(lambda s: shifted(probability, s).mean() - target, -3, 3, xtol=1e-12))


def by_group(data, groups, minimum=MIN_SEGMENT):
    """Ranking power and calibration within groups of loans."""
    rows = []
    for name, group in data.groupby(groups, observed=True):
        if len(group) < minimum:
            continue
        observed, predicted = group.is_bad.mean(), group.probability.mean()
        auc = discrimination(group.is_bad, -group.score)["auc"]
        rows.append({"group": str(name), "loans": len(group), "observed_bad_rate": observed,
                     "predicted_bad_rate": predicted, "predicted_over_observed": predicted / observed,
                     "auc": auc, "flag": bool(auc < 0.58 or not 0.8 <= predicted / observed <= 1.2)})
    return pd.DataFrame(rows)


def segment_report(data):
    bands = {
        "fico": pd.cut(data.fico_low, [0, 680, 700, 720, 1000], right=False),
        "income": pd.cut(data.annual_inc_combined, [0, 40000, 60000, 90000, np.inf], right=False),
        "loan_amount": pd.cut(data.loan_amnt, [0, 5000, 10000, 20000, np.inf], right=False),
        "purpose": data.purpose, "home_ownership": data.home_ownership,
        "lendingclub_grade_by_rate": pd.cut(data.benchmark_int_rate, [0, 8, 12, 16, 100], right=False),
    }
    return pd.concat([by_group(data, groups).assign(segment=name) for name, groups in bands.items()],
                     ignore_index=True)[["segment", "group", "loans", "observed_bad_rate",
                                         "predicted_bad_rate", "predicted_over_observed", "auc", "flag"]]


# ---- Sensitivity ----

SHOCKS = {
    "no change": {},
    "FICO score 20 points lower": {"fico_low": lambda x: x - 20},
    "income 10% lower than stated": {"annual_inc_combined": lambda x: x * 0.9,
                                     "dti_combined": lambda x: x / 0.9},
    "debt-to-income 5 points higher": {"dti_combined": lambda x: x + 5},
    "card utilisation 20 points higher": {"revol_util": lambda x: x + 20},
    "one more credit application": {"inq_last_6mths": lambda x: x + 1},
}


def sensitivity(card, data, cutoff, shift):
    rows = []
    for name, changes in SHOCKS.items():
        changed = add_derived(data.assign(**{c: change(data[c]) for c, change in changes.items()}))
        score = card.score(changed)
        rows.append({"change": name, "average_score": score.mean(),
                     "predicted_bad_rate": shifted(probability_of_bad(score), shift).mean(),
                     "approval_rate": (score >= cutoff).mean()})
    return pd.DataFrame(rows)


def variable_importance(card, data):
    """AUC lost when one variable is ignored (every loan gets its average points)."""
    points = card.points_table(data)
    full = discrimination(data.is_bad, -points.sum(axis=1))["auc"]
    return pd.DataFrame([
        {"variable": c.name,
         "auc_lost": full - discrimination(data.is_bad, -points.drop(columns=c.name).sum(axis=1))["auc"]}
        for c in card.characteristics]).sort_values("auc_lost", ascending=False, ignore_index=True)


# ---- Cut-off ----

def net_result(data, yearly_cost, holding_months=0):
    """Interest received - net principal loss - yearly cost of the average balance, per loan.

    Interest / rate gives the balance multiplied by the years it was outstanding, up to the
    last payment. A bad loan is still funded after that, until it is written off. The main
    results leave this out, so they look slightly too good; `holding_months` adds it.
    """
    balance_years = data.interest_received / (data.benchmark_int_rate / 100)
    if holding_months:
        unpaid = (data.funded_amnt - data.principal_received) * data.is_bad
        balance_years = balance_years + unpaid * holding_months / 12
    return data.interest_received - data.net_principal_loss - yearly_cost * balance_years


def cutoff_table(data, loss_given_bad):
    """What approving only loans at or above each score would have meant."""
    results = {cost: net_result(data, cost) for cost in COSTS_SHOWN}
    bad, good = data.is_bad.sum(), (1 - data.is_bad).sum()
    rows = []
    for cutoff in CUTOFFS:
        approved = data.score >= cutoff
        if not approved.any():
            break
        loans = data[approved]
        funded = loans.funded_amnt.sum()
        rows.append({
            "cutoff": cutoff, "approval_rate": approved.mean(), "bad_rate_approved": loans.is_bad.mean(),
            "bad_loans_avoided": 1 - loans.is_bad.sum() / bad,
            "good_loans_declined": 1 - (1 - loans.is_bad).sum() / good,
            "expected_loss_rate": (loans.probability * loans.funded_amnt).sum() * loss_given_bad / funded,
            "actual_loss_rate": loans.net_principal_loss.sum() / funded,
        } | {f"net_result_musd_cost_{cost:.0%}": results[cost][approved].sum() / 1e6
             for cost in COSTS_SHOWN})
    return pd.DataFrame(rows)


def choose_cutoff(table, yearly_cost=YEARLY_COST):
    best = int(table.cutoff[table[f"net_result_musd_cost_{yearly_cost:.0%}"].idxmax()])
    if best in (table.cutoff.min(), table.cutoff.max()):
        warnings.warn(f"The best cut-off, {best}, is at the edge of the range tried: "
                      "the rule found no real balance between risk and income.")
    return best


def cutoff_by_cost(data):
    """The cut-off the same rule gives under other cost assumptions."""
    rows = []
    for months in (0, HOLDING_MONTHS):
        for cost in COSTS_TESTED:
            result = net_result(data, cost, months)
            totals = pd.Series({c: result[data.score >= c].sum() / 1e6 for c in CUTOFFS})
            best = totals.idxmax()
            rows.append({"yearly_cost": cost, "months_held_after_last_payment": months,
                         "cutoff": best, "approval_rate": (data.score >= best).mean(),
                         "net_result_musd": totals[best], "net_result_musd_all_loans": result.sum() / 1e6,
                         "at_edge_of_range": best in (CUTOFFS[0], CUTOFFS[-1])})
    return pd.DataFrame(rows)


# ---- Limits ----

def rate(value, acceptable, explain):
    """Traffic light for a value where smaller is better."""
    return "green" if value <= acceptable else "amber" if value <= explain else "red"


def check_limits(data, bands, development_auc, auc, stability):
    ratio = data.probability.mean() / data.is_bad.mean()
    band_ratio = bands.predicted_bad_rate / bands.observed_bad_rate
    outside = int((~band_ratio.between(0.8, 1.2)).sum())
    reversals = int((bands.observed_bad_rate.diff().dropna() >= 0).sum())
    # A ratio above 1 and one below 1 are judged by how far they are from 1.
    # The 1e-9 keeps an exact limit such as 0.90 on the acceptable side.
    return pd.DataFrame([
        ("predicted / observed bad rate", ratio, rate(abs(ratio - 1) - 1e-9, 0.10, 0.20)),
        ("score bands outside 0.80 to 1.20", outside, rate(outside, 0, 2)),
        ("fall in AUC from development", development_auc - auc, rate(development_auc - auc, 0.03, 0.05)),
        ("reversals between score bands", reversals, rate(reversals, 0, 1)),
        ("score shift (PSI)", stability, rate(stability, 0.10, 0.25)),
    ], columns=["check", "value", "result"])


# ---- Run ----

def validate(sample, policy=None):
    """All reports for one sample. Returns them with the policy used."""
    card = Scorecard.load(MODEL)
    fingerprint = sha256(MODEL.read_bytes()).hexdigest()
    if not SETTINGS_FILE.exists():
        raise SystemExit("Choose the challenger settings first: python src/challenger.py")
    settings = read_json(SETTINGS_FILE)
    if policy and (policy["scorecard_sha256"], policy["challenger_settings"]) != (fingerprint, settings):
        raise RuntimeError("The scorecard or the challenger changed after the policy was saved.")
    development, data = load_sample("development"), load_sample(sample)
    development["score"], data["score"] = card.score(development), card.score(data)
    data["probability"] = probability_of_bad(data.score)
    challenger = fit_challenger(development).probability_of_bad(data)
    bad_loans = development[development.is_bad == 1]
    loss_given_bad = bad_loans.net_principal_loss.sum() / bad_loans.funded_amnt.sum()

    models = compare_models(data.is_bad, {
        "scorecard": -data.score, "challenger": challenger, "FICO score alone": -data.fico_low,
        "LendingClub interest rate (benchmark)": data.benchmark_int_rate})
    models["predicted_bad_rate"] = [data.probability.mean(), challenger.mean(), np.nan, np.nan]
    models["observed_bad_rate"] = data.is_bad.mean()
    bands = score_band_report(data.score, data.is_bad)
    development_auc = discrimination(development.is_bad, -development.score)["auc"]
    limits = check_limits(data, bands, development_auc, models.auc[0],
                          score_psi(development.score, data.score))
    reports = {
        "models": models, "limits": limits, "score_bands": bands,
        "input_shift": input_shift(card, development, data),
        "refitted_coefficients": refit_by_sample(card, data),
        "by_quarter": by_group(data, data.issue_month.dt.to_period("Q")).drop(columns="flag"),
        "segments": segment_report(data), "variable_importance": variable_importance(card, data),
    }

    if policy is None:
        overall = limits.result[0]
        shift = 0.0 if overall == "green" else recalibration_shift(data.probability, data.is_bad)
        reports["cutoffs"] = cutoff_table(data, loss_given_bad)
        reports["cutoff_by_cost"] = cutoff_by_cost(data)
        policy = {"scorecard_sha256": fingerprint, "challenger_settings": settings, "chosen_on": sample,
                  "cutoff": choose_cutoff(reports["cutoffs"]), "yearly_cost": YEARLY_COST,
                  "log_odds_shift": shift, "loss_given_bad": loss_given_bad}
    else:
        recalibrated = data.assign(probability=shifted(data.probability, policy["log_odds_shift"]))
        if policy["log_odds_shift"]:
            new_bands = bands.assign(predicted_bad_rate=shifted_bands(recalibrated))
            reports["limits_recalibrated"] = check_limits(
                recalibrated, new_bands, development_auc, models.auc[0], limits.value.iloc[-1])
            reports["score_bands_recalibrated"] = new_bands
        reports["cutoffs"] = cutoff_table(recalibrated, policy["loss_given_bad"])
    declined = data[data.score < policy["cutoff"]]
    reports["declined_loans"] = pd.DataFrame([{
        "cutoff": policy["cutoff"], "loans": len(declined), "share": len(declined) / len(data),
        "bad_rate": declined.is_bad.mean()}
        | {f"net_result_musd_cost_{c:.0%}": net_result(declined, c).sum() / 1e6 for c in COSTS_SHOWN}])
    reports["sensitivity"] = sensitivity(card, data, policy["cutoff"], policy["log_odds_shift"])
    return reports, policy


def shifted_bands(data):
    """Average recalibrated prediction in the same ten score bands."""
    band = pd.qcut(data.score.rank(method="first"), 10, labels=False)
    return data.probability.groupby(band).mean().to_numpy()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(final_test=False):
    if final_test:
        if not POLICY.exists():
            raise SystemExit("Run the 2014 validation first: python src/scorecard_validation.py")
        sample, policy = "final_test", read_json(POLICY)
    else:
        sample, policy = "validation", None
    folder = REPORT_DIR / sample
    if final_test and folder.exists():
        print("The final test was already run. This repeats it with the same saved choices.")
    reports, policy = validate(sample, policy)
    if not final_test and POLICY.exists() and read_json(POLICY) != policy:
        raise SystemExit("These results lead to other choices than the saved ones in "
                         f"{POLICY.name}. Nothing was written: saved choices are never replaced.")
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in reports.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
        print(f"\n{name}\n{frame.round(4).to_string(index=False)}")
    if not final_test:
        POLICY.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print("\nPolicy:", policy)


if __name__ == "__main__":
    main("--final-test" in sys.argv)
