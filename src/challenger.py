"""Challenger model: gradient boosted trees on the same inputs as the scorecard.

Run from the project root, after src/build_scorecard.py:
    python src/challenger.py

The settings are chosen by fitting on 2011-2012 and testing on 2013. The model is then
fitted again on all development loans. 2014 and 2015 are not read here.
Writes  models/challenger.json (settings only) and reports/validation/challenger_settings.csv

The trees may use all 16 candidate variables, with the same directions set in advance,
so a better result cannot come from extra data or from a relationship that makes no sense.
"""
from itertools import product
import json

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from build_scorecard import CANDIDATES, MODEL, discrimination, load_development
from sql_layer import ROOT

SETTINGS_FILE = MODEL.with_name("challenger.json")
REPORT_DIR = ROOT / "reports" / "validation"

GRID = [{"max_leaf_nodes": leaves, "max_iter": trees, "learning_rate": rate}
        for leaves, trees, rate in product((4, 8, 16), (150, 300, 600), (0.03, 0.08))]
FIXED = {"min_samples_leaf": 500, "early_stopping": False, "random_state": 0}
NUMERIC = [c.name for c in CANDIDATES if c.risk_when != "category"]
CATEGORICAL = [c.name for c in CANDIDATES if c.risk_when == "category"]


class Challenger:
    """Trees that may only move risk in the direction expected for each numeric variable."""

    def __init__(self, **settings):
        self.settings = settings

    def _inputs(self, data):
        frame = data[NUMERIC].astype(float)
        # A category never seen in development becomes missing.
        return frame.assign(**{
            name: pd.Categorical(data[name].where(data[name].isin(known)), categories=known)
            for name, known in self.categories.items()})

    def fit(self, data, is_bad):
        self.categories = {name: sorted(data[name].dropna().unique()) for name in CATEGORICAL}
        direction = {c.name: 1 if c.risk_when == "high" else -1
                     for c in CANDIDATES if c.risk_when != "category"}
        self.model = HistGradientBoostingClassifier(
            monotonic_cst=direction, categorical_features="from_dtype", **FIXED, **self.settings)
        self.model.fit(self._inputs(data), is_bad)
        return self

    def probability_of_bad(self, data):
        return self.model.predict_proba(self._inputs(data))[:, 1]


def choose_settings(data):
    """Compare the settings on 2013 loans, using models fitted on 2011-2012."""
    early, late = data[data.issue_year <= 2012], data[data.issue_year == 2013]
    rows = []
    for settings in GRID:
        model = Challenger(**settings).fit(early, early.is_bad)
        rows.append(settings
                    | {"auc_2011_2012": discrimination(early.is_bad, model.probability_of_bad(early))["auc"],
                       "auc_2013": discrimination(late.is_bad, model.probability_of_bad(late))["auc"]})
    return pd.DataFrame(rows).sort_values("auc_2013", ascending=False, ignore_index=True)


def fit_challenger(data):
    """The challenger with its saved settings, fitted on the development loans."""
    return Challenger(**json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))).fit(data, data.is_bad)


def main():
    data = load_development()
    table = choose_settings(data)
    best = {name: table[name].iloc[0].item() for name in GRID[0]}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT_DIR / "challenger_settings.csv", index=False)
    SETTINGS_FILE.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(table.round(4).to_string(index=False), "\nChosen:", best)
    risk = fit_challenger(data).probability_of_bad(data)
    print("Fitted on all development loans, AUC there:", round(discrimination(data.is_bad, risk)["auc"], 4))


if __name__ == "__main__":
    main()
