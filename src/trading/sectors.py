"""SIC codes -> the Fama-French 12 industries (Ken French's "Siccodes12" definitions).

The SEC records a SIC (Standard Industrial Classification) code for every
filer, including companies that have since been acquired or delisted, so this
gives point-in-time sector history where Wikipedia's GICS sectors only cover
today's members. Codes outside every range, and missing codes, are "Other".
"""

import pandas as pd

FF12 = {
    1: "NoDur",  # consumer non-durables: food, tobacco, textiles, apparel, toys
    2: "Durbl",  # consumer durables: cars, TVs, furniture, household appliances
    3: "Manuf",  # manufacturing: machinery, trucks, planes, paper, printing
    4: "Enrgy",  # oil, gas and coal
    5: "Chems",  # chemicals
    6: "BusEq",  # business equipment: computers, software, electronics
    7: "Telcm",  # telephone and television transmission
    8: "Utils",  # utilities
    9: "Shops",  # wholesale, retail and some services
    10: "Hlth",  # healthcare, medical equipment, drugs
    11: "Money",  # finance (banks, insurance, REITs)
    12: "Other",
}
RANGES: dict[int, list[tuple[int, int]]] = {
    1: [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
    2: [
        (2500, 2519),
        (2590, 2599),
        (3630, 3659),
        (3710, 3711),
        (3714, 3714),
        (3716, 3716),
        (3750, 3751),
        (3792, 3792),
        (3900, 3939),
        (3990, 3999),
    ],
    3: [
        (2520, 2589),
        (2600, 2699),
        (2750, 2769),
        (3000, 3099),
        (3200, 3569),
        (3580, 3629),
        (3700, 3709),
        (3712, 3713),
        (3715, 3715),
        (3717, 3749),
        (3752, 3791),
        (3793, 3799),
        (3830, 3839),
        (3860, 3899),
    ],
    4: [(1200, 1399), (2900, 2999)],
    5: [(2800, 2829), (2840, 2899)],
    6: [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
    7: [(4800, 4899)],
    8: [(4900, 4949)],
    9: [(5000, 5999), (7200, 7299), (7600, 7699)],
    10: [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],
    11: [(6000, 6999)],
}


def ff12(sic) -> int:
    """Fama-French 12 industry number (1-12) for a SIC code; 12 (Other) when unknown."""
    if sic is None or pd.isna(sic):
        return 12
    code = int(sic)
    for industry, ranges in RANGES.items():
        if any(lo <= code <= hi for lo, hi in ranges):
            return industry
    return 12


def symbol_sectors(ciks: pd.DataFrame, overrides: dict[str, int] | None = None) -> pd.Series:
    """symbol -> FF12 number from company_ciks rows (symbol, sic)."""
    s = pd.Series({sym: ff12(sic) for sym, sic in ciks[["symbol", "sic"]].itertuples(index=False)})
    for sym, ind in (overrides or {}).items():
        s[sym] = ind
    return s.rename("sector")
