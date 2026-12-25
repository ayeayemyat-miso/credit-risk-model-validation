"""Irish mortgage limits: a rules calculator, separate from the US scorecard.

It never estimates default risk. LendingClub loans are unsecured US personal loans and say
nothing about Irish mortgages.

Limits, allowances and exemptions: Central Bank of Ireland mortgage measures.
Everything in OWN_ASSUMPTIONS is this project's choice, not regulation.
"""
from dataclasses import dataclass
from math import floor

CHECKED_ON = "25 December 2026"
SOURCES = {
    "Central Bank of Ireland: mortgage measures":
        "https://www.centralbank.ie/financial-system/financial-stability/"
        "macro-prudential-policy/mortgage-measures",
    "S.I. No. 546/2022":
        "https://www.irishstatutebook.ie/eli/2022/si/546/made/en/print",
    "S.I. No. 141/2026 (amendment)":
        "https://www.irishstatutebook.ie/eli/2026/si/141/made/en/print",
}


@dataclass(frozen=True)
class Limits:
    label: str
    loan_to_income: float | None       # None: no limit applies
    loan_to_value: float
    allowance: float                   # share of the lender's lending allowed above the limits


BUYERS = {
    "first_time": Limits("First-time buyer", 4.0, 0.90, 0.15),
    "second": Limits("Second or subsequent buyer", 3.5, 0.90, 0.15),
    "buy_to_let": Limits("Buy-to-let", None, 0.70, 0.10),
}

FIRST_TIME_BUYER = (
    "Someone who never had a housing loan. In a joint application, everyone must qualify. "
    "The rules also count some people who had one: after a relationship ended, if they no longer "
    "own or owe anything on that home; after insolvency or bankruptcy; and first-time buyers "
    "who borrow more on the same home.")

# Loan type: (label, is the income limit lifted?, is the value limit lifted?)
LOAN_TYPES = {
    "standard": ("Standard purchase", False, False),
    "bridging": ("Principal home bridging loan (18 months or less, no capital repaid before the sale "
                 "or the end of the term)", True, False),
    "negative_equity": ("Moving home from negative equity", False, True),
    "lifetime": ("Lifetime mortgage", True, False),
    "switcher": ("Switching lender without borrowing more", True, True),
    "arrears": ("Restructuring because of arrears or pre-arrears", True, True),
}

# Loan types that exist only for some buyers: bridging and lifetime loans need a principal home,
# and the negative equity exemption is for people selling a home they already have.
ONLY_FOR = {"bridging": ("first_time", "second"), "lifetime": ("first_time", "second"),
            "negative_equity": ("second",)}

OWN_ASSUMPTIONS = {"stress_points": 2.0, "repayment_share": 0.35, "rent_cover": 1.25}


def loan_types_for(buyer):
    return [name for name in LOAN_TYPES if buyer in ONLY_FOR.get(name, BUYERS)]


def check_limits(buyer, income, loan, value, loan_type="standard"):
    """Compare a loan with the limits.

    For a bridging loan, `value` is the value of the original home, not the new one.
    `within` is None where no limit applies. `highest_loan` is rounded down to whole euro.
    """
    if min(income, loan, value) <= 0:
        raise ValueError("Income, loan and property value must be above zero.")
    if loan_type not in loan_types_for(buyer):
        raise ValueError(f"{LOAN_TYPES[loan_type][0]} is not possible for: {BUYERS[buyer].label}.")
    limits = BUYERS[buyer]
    _, no_income_limit, no_value_limit = LOAN_TYPES[loan_type]
    income_limit = None if no_income_limit else limits.loan_to_income
    value_limit = None if no_value_limit else limits.loan_to_value

    def compare(ratio, limit, base):
        if limit is None:
            return {"ratio": ratio, "limit": None, "within": None, "highest_loan": None}
        # The tolerance keeps a loan exactly at the limit inside it.
        return {"ratio": ratio, "limit": limit, "within": ratio <= limit + 1e-9,
                "highest_loan": limit * base}

    checks = {"loan_to_income": compare(loan / income, income_limit, income),
              "loan_to_value": compare(loan / value, value_limit, value)}
    highest = [c["highest_loan"] for c in checks.values() if c["highest_loan"] is not None]
    return checks | {"within_limits": all(c["within"] is not False for c in checks.values()),
                     "highest_loan": floor(min(highest) + 1e-6) if highest else None,
                     "allowance": limits.allowance}


def monthly_repayment(loan, yearly_rate_percent, years):
    """Level monthly repayment of capital and interest."""
    if loan <= 0 or years <= 0 or yearly_rate_percent < 0:
        raise ValueError("Loan and term must be above zero, and the rate cannot be negative.")
    months, rate = round(years * 12), yearly_rate_percent / 1200
    return loan / months if rate == 0 else loan * rate / (1 - (1 + rate) ** -months)


def affordability(income, loan, yearly_rate_percent, years, other_debt=0.0,
                  stress_points=OWN_ASSUMPTIONS["stress_points"]):
    """Debt payments as a share of gross monthly income, now and at a higher rate."""
    if income <= 0 or other_debt < 0 or stress_points < 0:
        raise ValueError("Income must be above zero. Other debt and stress cannot be negative.")
    now = monthly_repayment(loan, yearly_rate_percent, years)
    stressed = monthly_repayment(loan, yearly_rate_percent + stress_points, years)
    return {"repayment": now, "stressed_repayment": stressed,
            "share": (now + other_debt) * 12 / income,
            "stressed_share": (stressed + other_debt) * 12 / income}


def rent_cover(monthly_rent, repayment):
    """Rent divided by the mortgage repayment, for buy-to-let."""
    if monthly_rent < 0 or repayment <= 0:
        raise ValueError("Rent cannot be negative and the repayment must be above zero.")
    return monthly_rent / repayment
