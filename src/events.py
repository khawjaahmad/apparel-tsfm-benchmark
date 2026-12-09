"""Known-in-advance calendar events for Pakistan (Pakistan observance dates, checked against government holiday notifications)."""
import pandas as pd

# Pakistan observance dates (Central Ruet-e-Hilal Committee; checked against
# timeanddate.com / calendarific.com and contemporary news reports)
EID_UL_FITR = pd.to_datetime(["2016-07-06", "2017-06-26", "2018-06-16"])
EID_UL_ADHA = pd.to_datetime(["2016-09-13", "2017-09-02", "2018-08-22"])
EIDS = EID_UL_FITR.append(EID_UL_ADHA).sort_values()


def last_friday_of_november(year: int) -> pd.Timestamp:
    d = pd.Timestamp(f"{year}-11-30")
    return d - pd.Timedelta(days=(d.weekday() - 4) % 7)


def event_covariates(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Binary daily flags: pre-Eid rush, Eid shutdown, Ramadan, November mega-sale, old 10-day Eid window."""
    cov = pd.DataFrame(0.0, index=index, columns=["pre_eid_rush", "eid_shutdown", "ramadan", "big_sale", "eid_window_old"])
    for e in EIDS:
        r = (index - e).days
        cov.loc[(r >= -14) & (r <= -4), "pre_eid_rush"] = 1
        cov.loc[(r >= -3) & (r <= 3), "eid_shutdown"] = 1
        cov.loc[(r >= -10) & (r <= 0), "eid_window_old"] = 1
    for e in EID_UL_FITR:  # Ramadan: the ~30 days before Eid ul Fitr
        r = (index - e).days
        cov.loc[(r >= -30) & (r <= -1), "ramadan"] = 1
    for y in sorted(set(index.year)):  # sale week: Friday before the last Friday of Nov .. following Sunday
        lf = last_friday_of_november(y)
        cov.loc[(index >= lf - pd.Timedelta(days=7)) & (index <= lf + pd.Timedelta(days=2)), "big_sale"] = 1
    cov.index.name = "timestamp"
    return cov
