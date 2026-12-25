"""Points-based credit scorecard: WOE binning, logistic regression, points, reason codes.

Conventions
    WOE     = ln(share of good loans in the bin / share of bad loans in the bin);
              positive means safer than average.
    Score   = higher is safer. BASE_SCORE points mean BASE_ODDS good loans per bad
              loan, and every PDO points double those odds.
    Bins    are [lower, upper): the lower limit belongs to the bin.
"""
from dataclasses import asdict, dataclass, field
import json

import numpy as np
import pandas as pd

BASE_SCORE = 600
BASE_ODDS = 30
PDO = 40

MIN_BIN_SHARE = 0.05       # each numeric bin holds at least 5% of loans
MIN_CATEGORY_SHARE = 0.01  # rarer categories are pooled before binning
MIN_MISSING_SHARE = 0.01   # below this, missing values take the riskiest bin
MAX_BINS = 6
MERGE_Z = 2.576            # merge neighbours unless different at the 1% level
MIN_IV = 0.02              # common rule of thumb; raised from 0.01, see docs/scorecard_decisions.md
MAX_CORRELATION = 0.6
MAX_P_VALUE = 0.01
MAX_REASONS = 4
MIN_REASON_POINTS = 3      # a smaller shortfall is not worth calling a reason


@dataclass(frozen=True)
class Candidate:
    """A variable the scorecard may use, with the direction expected in advance."""
    name: str
    label: str
    risk_when: str   # "high", "low" or "category"
    reason: str      # text shown to an applicant who loses points here


@dataclass
class Characteristic:
    name: str
    label: str
    reason: str
    kind: str                      # "numeric" or "category"
    limits: list                   # numeric: lower limits of bins 2..n
    categories: list               # category: list of category names per bin
    has_missing_bin: bool          # when true, the last bin holds missing values;
                                   # when false, loans and bad count known values only
    loans: list
    bad: list
    woe: list
    iv: float
    coefficient: float = 0.0
    points: list = field(default_factory=list)
    average_points: float = 0.0

    def bin_index(self, values):
        """Bin number of each value. Missing or unseen values without their own bin
        go to the riskiest bin, so unknown information never helps an applicant."""
        values = pd.Series(values)
        riskiest = int(np.argmin(self.woe))
        if self.kind == "numeric":
            numbers = pd.to_numeric(values).to_numpy(dtype=float)
            if np.isinf(numbers).any() or (numbers < 0).any():
                raise ValueError(f"{self.label}: negative or infinite values are not possible.")
            index = np.searchsorted(self.limits, numbers, side="right")
        else:
            lookup = {name: i for i, names in enumerate(self.categories) for name in names}
            index = values.map(lookup).fillna(riskiest).to_numpy(dtype=int)
        missing = values.isna().to_numpy()
        return np.where(missing, len(self.woe) - 1 if self.has_missing_bin else riskiest, index)

    def is_unknown(self, values):
        """True where the value is missing, or is a category never seen in development."""
        values = pd.Series(values)
        if self.kind == "category":
            return ~values.isin([name for names in self.categories for name in names]).to_numpy()
        return values.isna().to_numpy()

    def bin_labels(self):
        if self.kind == "numeric":
            limits = [f"{value:,.6g}" if abs(value) < 1000 else f"{value:,.0f}" for value in self.limits]
            labels = ([f"below {limits[0]}"]
                      + [f"{low} to below {high}" for low, high in zip(limits, limits[1:])]
                      + [f"{limits[-1]} or more"]) if limits else ["all values"]
        else:
            labels = [", ".join(names) for names in self.categories]
        return labels + (["missing"] if self.has_missing_bin else [])


# ---- Binning ----

def woe_and_iv(loans, bad):
    """WOE per bin and total information value. 0.5 is added so an empty cell stays finite."""
    loans, bad = np.asarray(loans, float), np.asarray(bad, float)
    good_share = (loans - bad + 0.5) / (loans - bad + 0.5).sum()
    bad_share = (bad + 0.5) / (bad + 0.5).sum()
    woe = np.log(good_share / bad_share)
    return woe, float(((good_share - bad_share) * woe).sum())


def difference_z(loans, bad, i):
    """Size of the bad-rate difference between bins i and i+1, in standard errors."""
    n1, n2, b1, b2 = loans[i], loans[i + 1], bad[i], bad[i + 1]
    pooled = (b1 + b2) / (n1 + n2)
    error = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return abs(b1 / n1 - b2 / n2) / error if error > 0 else 0.0


def merge_bins(loans, bad, rising, total):
    """Merge neighbouring bins and return the first original bin of each final bin.

    Order of the rules: bad rate must move in one direction only, every bin must be
    large enough, neighbours must differ significantly, at most MAX_BINS remain.
    """
    loans, bad, starts = list(loans), list(bad), list(range(len(loans)))
    sign = 1 if rising else -1

    def merge(i):
        loans[i:i + 2] = [loans[i] + loans[i + 1]]
        bad[i:i + 2] = [bad[i] + bad[i + 1]]
        del starts[i + 1]

    while len(loans) > 1:
        steps = [sign * (bad[i + 1] / loans[i + 1] - bad[i] / loans[i]) for i in range(len(loans) - 1)]
        if min(steps) <= 0:
            merge(int(np.argmin(steps)))
            continue
        distance = [difference_z(loans, bad, i) for i in range(len(loans) - 1)]
        small = int(np.argmin(loans))
        if loans[small] < MIN_BIN_SHARE * total:
            neighbours = [i for i in (small - 1, small) if 0 <= i < len(distance)]
            merge(min(neighbours, key=distance.__getitem__))
        elif min(distance) < MERGE_Z or len(loans) > MAX_BINS:
            merge(int(np.argmin(distance)))
        else:
            break
    return starts


def bin_candidate(candidate, values, is_bad):
    """Build the WOE bins of one variable."""
    values = pd.Series(values).reset_index(drop=True)
    is_bad = np.asarray(is_bad, dtype=int)
    total = len(values)
    known = values.notna().to_numpy()
    has_missing_bin = bool((~known).mean() >= MIN_MISSING_SHARE)

    limits, categories = [], []
    if candidate.risk_when == "category":
        kind = "category"
        text = values[known].astype(str)
        share = text.value_counts() / total
        rare = sorted(share.index[share < MIN_CATEGORY_SHARE])
        groups = [[name] for name in share.index if name not in rare] + ([rare] if rare else [])
        lookup = {name: i for i, names in enumerate(groups) for name in names}
        index = text.map(lookup).to_numpy(dtype=int)
        loans = np.bincount(index, minlength=len(groups))
        bad = np.bincount(index, is_bad[known], minlength=len(groups))
        order = np.argsort(bad / loans, kind="stable")
        groups, loans, bad = [groups[i] for i in order], loans[order], bad[order]
        starts = merge_bins(loans, bad, rising=True, total=total)
        for start, end in zip(starts, starts[1:] + [len(groups)]):
            categories.append(sorted(name for names in groups[start:end] for name in names))
    else:
        kind = "numeric"
        numbers = values[known].to_numpy(dtype=float)
        cuts = np.unique(np.quantile(numbers, np.arange(0.05, 1, 0.05), method="lower"))
        cuts = cuts[cuts > numbers.min()]
        index = np.searchsorted(cuts, numbers, side="right")
        loans = np.bincount(index, minlength=len(cuts) + 1)
        bad = np.bincount(index, is_bad[known], minlength=len(cuts) + 1)
        starts = merge_bins(loans, bad, rising=candidate.risk_when == "high", total=total)
        limits = [float(cuts[start - 1]) for start in starts[1:]]

    loans, bad = np.add.reduceat(loans, starts), np.add.reduceat(bad, starts)
    if has_missing_bin:
        loans = np.append(loans, (~known).sum())
        bad = np.append(bad, is_bad[~known].sum())
    woe, iv = woe_and_iv(loans, bad)
    return Characteristic(candidate.name, candidate.label, candidate.reason, kind, limits, categories,
                          has_missing_bin, [int(n) for n in loans], [int(n) for n in bad],
                          [float(w) for w in woe], iv)


# ---- Regression ----

def fit_logistic(x, y, tolerance=1e-10):
    """Plain maximum-likelihood logistic regression (Newton's method).

    Returns coefficients (intercept first) and two-sided p-values.
    """
    from scipy.stats import norm
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ beta))
        information = design.T @ (design * (p * (1 - p))[:, None])
        step = np.linalg.solve(information, design.T @ (y - p))
        beta += step
        if np.abs(step).max() < tolerance:
            break
    else:
        raise RuntimeError("Logistic regression did not converge.")
    errors = np.sqrt(np.diag(np.linalg.inv(information)))
    return beta, 2 * norm.sf(np.abs(beta / errors))


def woe_table(characteristics, data):
    return np.column_stack([np.asarray(c.woe)[c.bin_index(data[c.name])] for c in characteristics])


# ---- Scorecard ----

@dataclass
class Scorecard:
    characteristics: list
    intercept: float
    selection: list          # one record per candidate: what happened to it and why

    def points_table(self, data):
        """Points of each loan (row) for each characteristic (column)."""
        return pd.DataFrame({c.name: np.asarray(c.points)[c.bin_index(data[c.name])]
                             for c in self.characteristics}, index=data.index)

    def score(self, data):
        return self.points_table(data).sum(axis=1)

    def reasons(self, data):
        """Up to MAX_REASONS reasons per loan: where it scores furthest below the average loan.

        When points were lost because a value is missing or not recognised, the reason says so.
        """
        points = self.points_table(data)
        shortfall = np.array([c.average_points for c in self.characteristics]) - points.to_numpy()
        unknown = np.column_stack([c.is_unknown(data[c.name]) for c in self.characteristics])
        known_text = [c.reason for c in self.characteristics]
        unknown_text = [f"{c.label}: missing or not recognised" for c in self.characteristics]
        result = []
        for row, missing in zip(shortfall, unknown):
            order = np.argsort(-row, kind="stable")[:MAX_REASONS]
            result.append([unknown_text[i] if missing[i] else known_text[i]
                           for i in order if row[i] >= MIN_REASON_POINTS])
        return pd.Series(result, index=data.index)

    def save(self, path):
        content = {"base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO} | asdict(self)
        # Same bytes on every system: the saved policy stores a SHA-256 of this file.
        path.write_text(json.dumps(content, indent=2), encoding="utf-8", newline="\r\n")

    @classmethod
    def load(cls, path):
        content = json.loads(path.read_text(encoding="utf-8"))
        if (content["base_score"], content["base_odds"], content["pdo"]) != (BASE_SCORE, BASE_ODDS, PDO):
            raise ValueError("The saved scorecard uses a different points scale.")
        return cls([Characteristic(**c) for c in content["characteristics"]],
                   content["intercept"], content["selection"])


def probability_of_bad(score):
    """Bad probability implied by a score."""
    odds = BASE_ODDS * 2 ** ((np.asarray(score, float) - BASE_SCORE) / PDO)
    return 1 / (1 + odds)


def assign_points(characteristics, intercept):
    """Share the scaled intercept equally and round each bin to whole points."""
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    share = (offset - factor * intercept) / len(characteristics)
    for c in characteristics:
        c.points = [int(round(share - factor * c.coefficient * woe)) for woe in c.woe]
        c.average_points = float(np.average(c.points, weights=c.loans))


def build_scorecard(data, is_bad, candidates):
    """Bin, select and fit. Every choice uses only the data passed in."""
    is_bad = np.asarray(is_bad, dtype=int)
    binned = {c.name: bin_candidate(c, data[c.name], is_bad) for c in candidates}
    decision = {}
    chosen = []
    # Strongest first, so of two similar variables the stronger one stays.
    for c in sorted(binned.values(), key=lambda c: -c.iv):
        if c.iv < MIN_IV:
            decision[c.name] = f"dropped: information value below {MIN_IV}"
            continue
        column = woe_table([c], data)[:, 0]
        clash = next((other for other, kept in chosen
                      if abs(np.corrcoef(column, kept)[0, 1]) > MAX_CORRELATION), None)
        if clash:
            decision[c.name] = f"dropped: too similar to {clash.name}"
        else:
            chosen.append((c, column))
    chosen = [c for c, _ in chosen]

    while True:
        if not chosen:
            raise ValueError("No candidate variable is usable.")
        beta, p_values = fit_logistic(woe_table(chosen, data), is_bad)
        # Safer bins have higher WOE, so every coefficient must be negative.
        worst = max(range(len(chosen)), key=lambda i: (beta[i + 1] >= 0, p_values[i + 1]))
        if beta[worst + 1] >= 0:
            decision[chosen.pop(worst).name] = "dropped: wrong sign next to the other variables"
        elif p_values[worst + 1] > MAX_P_VALUE:
            decision[chosen.pop(worst).name] = "dropped: not significant next to the other variables"
        else:
            break
    for c, b in zip(chosen, beta[1:]):
        c.coefficient = float(b)
        decision[c.name] = "used"
    assign_points(chosen, float(beta[0]))
    selection = [{"variable": c.name, "label": c.label, "information_value": round(c.iv, 4),
                  "bins": len(c.woe), "decision": decision[c.name]}
                 for c in sorted(binned.values(), key=lambda c: -c.iv)]
    return Scorecard(chosen, float(beta[0]), selection)
