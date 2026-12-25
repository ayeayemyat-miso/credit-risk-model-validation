"""Expected credit loss of one 36-month loan: a teaching example, not an IFRS 9 model.

    loss = chance of default x balance at that time x share lost x discount factor

Stage 1: defaults in the next 12 months.  Stage 2: defaults over the remaining life.
Stage 3: already in default, so the loss applies to the whole balance.

It replaces the portfolio figure of the earlier version of this project, which applied the
original loan amounts to loans that were almost repaid and assigned stages at random.

What the data supports: whether and when a loan stopped paying and was charged off, and when
the others were repaid (reports/sql/loan_timing.csv, loans issued in 2011-2013). It has no
history of late payments, so 90 days past due only stands in for charge-off, and the chance
that a late loan defaults is an assumption.
"""
import numpy as np
import pandas as pd

from irish_mortgage import monthly_repayment

TERM = 36
# Last payment in month k: the payment of month k + 1 is missed and is 90 days late in k + 4.
PAYMENT_TO_DEFAULT = 4
# Net loss / unpaid principal on bad development loans (2011-2013). Missed interest is left
# out and recoveries are not discounted, so it is slightly too low.
LOSS_GIVEN_DEFAULT = 0.895
# 30 and 90 days past due are the presumptions in IFRS 9 (5.5.11 and B5.5.37), which a lender
# can rebut. The rule for a rise in risk is this project's own.
STAGE_2_DAYS, STAGE_3_DAYS, STAGE_2_RISK_RATIO = 30, 90, 2.0
LATE_DEFAULT_CHANCE = 0.5     # this project's assumption for loans 31 to 89 days late


def loan_timing(table):
    """Share of bad loans by month of last payment (0-35), and of repaid loans (0-36)."""
    bad, repaid = (table.sort_values("month")[name].to_numpy(float) for name in ("bad_loans", "repaid_loans"))
    bad = np.append(bad[:TERM - 1], bad[TERM - 1:].sum())
    return bad / bad.sum(), repaid / repaid.sum()


def stage(days_past_due, risk_ratio):
    if days_past_due >= STAGE_3_DAYS:
        return 3
    return 2 if days_past_due > STAGE_2_DAYS or risk_ratio >= STAGE_2_RISK_RATIO else 1


def balances(loan, yearly_rate_percent):
    """Scheduled balance after payment 0, 1, ... 36."""
    payment, rate = monthly_repayment(loan, yearly_rate_percent, TERM / 12), yearly_rate_percent / 1200
    result = [float(loan)]
    for _ in range(TERM):
        result.append(result[-1] * (1 + rate) - payment)
    return np.maximum(result, 0)


def expected_credit_loss(loan, yearly_rate_percent, probability, payments_made, timing,
                         days_past_due=0, risk_ratio=1.0, late_default_chance=LATE_DEFAULT_CHANCE,
                         loss_given_default=LOSS_GIVEN_DEFAULT):
    """Expected loss of one loan after `payments_made` payments.

    `probability` is the chance, seen on day one, of the loan ever going bad (for example from
    the scorecard). `risk_ratio` scales the remaining risk: 1 means unchanged since day one.
    `late_default_chance` replaces the remaining risk of a loan 31 to 89 days late, if higher.
    """
    if not (loan > 0 and yearly_rate_percent >= 0 and 0 < probability < 1 and risk_ratio > 0
            and 0 <= payments_made < TERM and 0 <= loss_given_default <= 1 and days_past_due >= 0
            and 0 <= late_default_chance <= 1):
        raise ValueError("One of the inputs is outside its possible range.")
    bad, repaid = timing
    balance = balances(loan, yearly_rate_percent)
    now = balance[payments_made]

    # Risk still ahead, among loans neither gone bad nor repaid early by now.
    last_payment = np.arange(payments_made, TERM)
    still_open = (probability * bad[payments_made:].sum()
                  + (1 - probability) * repaid[payments_made + 1:].sum())
    chance = probability * bad[payments_made:] / still_open * risk_ratio
    capped = chance.sum() > 1
    if capped:
        chance = chance / chance.sum()
    months_ahead = last_payment - payments_made + PAYMENT_TO_DEFAULT
    late = STAGE_2_DAYS < days_past_due < STAGE_3_DAYS
    if late:             # default, if it comes, is less than two months away
        chance = np.array([max(late_default_chance, chance.sum())])
        last_payment = np.array([payments_made])
        months_ahead = np.array([(STAGE_3_DAYS - days_past_due) / 30])

    loss = (chance * balance[last_payment] * loss_given_default
            / (1 + yearly_rate_percent / 1200) ** months_ahead)
    next_year = months_ahead <= 12
    result = {"stage": stage(days_past_due, risk_ratio), "balance": now, "late": late, "capped": capped,
              "chance_12_months": chance[next_year].sum(), "chance_lifetime": chance.sum(),
              "loss_12_months": loss[next_year].sum(), "loss_lifetime": loss.sum(),
              "loss_if_defaulted": now * loss_given_default}
    result["expected_credit_loss"] = {1: result["loss_12_months"], 2: result["loss_lifetime"],
                                      3: result["loss_if_defaulted"]}[result["stage"]]
    result["by_month"] = pd.DataFrame({"months_ahead": months_ahead, "chance_of_default": chance,
                                       "balance": balance[last_payment], "expected_loss": loss})
    return result
