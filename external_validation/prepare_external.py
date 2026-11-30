"""Build comparable customer landmarks without using post-cutoff features."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from acquire import DATA

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LOOKBACK = 60
HORIZON = 28
SOURCE_DATES = pd.to_datetime(["2011-03-01", "2011-06-01", "2011-08-31", "2011-11-11"])
TARGET_DATE = pd.Timestamp("2023-06-18")
sys.path.insert(0, str(HERE.parent))
from data_pipeline import classify, customer_features, read_source


def landmark(sales, cutoff):
    frame, _ = customer_features(sales, cutoff, LOOKBACK)
    assert frame.last_purchase.lt(cutoff).all()
    future = sales.InvoiceDate.ge(cutoff) & sales.InvoiceDate.lt(
        cutoff + pd.Timedelta(days=HORIZON))
    frame["bought_again"] = frame.index.isin(sales.loc[future, "CustomerID"]).astype(int)
    frame["cutoff"] = cutoff
    return frame.reset_index()


def prepare_source():
    raw, _ = read_source()
    df, _ = classify(raw)
    sales = df.loc[df.valid_goods_purchase & df.CustomerID.notna()].copy()
    assert SOURCE_DATES.min() - pd.Timedelta(days=LOOKBACK) >= sales.InvoiceDate.min()
    assert SOURCE_DATES.max() + pd.Timedelta(days=HORIZON) <= sales.InvoiceDate.max()
    out = pd.concat([landmark(sales, cutoff) for cutoff in SOURCE_DATES], ignore_index=True)
    out.to_pickle(RESULTS / "source_landmarks.pkl")
    print(f"UCI calibration prepared: {len(out):,} landmark observations", flush=True)


def fx_series():
    data = pd.read_csv(DATA / "ecb_reference_fx.csv", usecols=["CURRENCY", "TIME_PERIOD", "OBS_VALUE"])
    x = data.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
    assert {"GBP", "KRW"} <= set(x)
    fx = (x.GBP / x.KRW).dropna()
    # A reference rate can be used on the next Seoul calendar date.
    fx.index = pd.to_datetime(fx.index) + pd.Timedelta(days=1)
    return fx.reindex(pd.date_range(fx.index.min(), "2023-07-18")).ffill()


def prepare_target():
    cols = ["user_id", "order_id", "product_id", "initial_paid_at", "unit_price", "quantity",
            "status_code", "total_product_price"]
    path = DATA / "raw_data_katchers.csv"
    raw = pd.read_csv(path, sep="\t", usecols=cols, dtype={"user_id": "string", "order_id": "string",
                      "product_id": "string", "status_code": "string"}, low_memory=False)
    # Full-row equality is determined without surfacing unused fields.
    duplicates = pd.read_csv(path, sep="\t", dtype="string", low_memory=False).duplicated()
    s = pd.to_numeric(raw.initial_paid_at, errors="coerce")
    assert 1.6e12 < s.median() < 1.8e12, "Expected epoch milliseconds"
    dates = pd.to_datetime(s, unit="ms", errors="coerce", utc=True).dt.tz_convert(
        "Asia/Seoul").dt.tz_localize(None)
    price = pd.to_numeric(raw.unit_price, errors="coerce")
    quantity = pd.to_numeric(raw.quantity, errors="coerce")
    total = pd.to_numeric(raw.total_product_price, errors="coerce")
    complete = raw[["user_id", "order_id", "product_id"]].notna().all(axis=1) & dates.notna()
    positive = np.isfinite(price) & np.isfinite(quantity) & price.gt(0) & quantity.gt(0)
    qualified = complete & positive & ~duplicates
    statuses = pd.DataFrame({"status_code": raw.status_code, "rows": 1, "candidate": qualified})
    statuses.groupby("status_code", dropna=False).sum().to_csv(RESULTS / "target_status_audit.csv")
    assert dates.min().date() == pd.Timestamp("2023-04-19").date()
    assert dates.max().date() == pd.Timestamp("2023-07-17").date()
    assert TARGET_DATE - pd.Timedelta(days=LOOKBACK) == dates.min().normalize()
    assert TARGET_DATE + pd.Timedelta(days=HORIZON) <= dates.max().normalize()
    sales = raw.loc[qualified, ["user_id", "order_id", "product_id"]].rename(
        columns={"user_id": "CustomerID", "order_id": "InvoiceNo", "product_id": "StockCode"})
    sales["InvoiceDate"] = dates.loc[qualified]
    sales["Quantity"] = quantity.loc[qualified]
    rates = fx_series()
    fx = sales.InvoiceDate.dt.normalize().map(rates)
    assert fx.notna().all() and fx.between(.0004, .001).all()
    sales["value_gbp"] = price.loc[qualified] * sales.Quantity * fx
    assert sales.groupby("InvoiceNo").CustomerID.nunique().max() == 1
    out = landmark(sales, TARGET_DATE)
    out.to_pickle(RESULTS / "target_landmark.pkl")
    audit = {"raw_rows": len(raw), "first_paid_timestamp_seoul": str(dates.min()),
             "last_paid_timestamp_seoul": str(dates.max()), "invalid_or_missing_dates": int(dates.isna().sum()),
             "exact_duplicate_repeats": int(duplicates.sum()), "candidate_paid_event_rows": len(sales),
             "min_gbp_per_krw": float(fx.min()), "max_gbp_per_krw": float(fx.max()),
             "line_value_matches_source_total_share": float(np.isclose(
                 price.loc[qualified] * quantity.loc[qualified], total.loc[qualified],
                 atol=.01, rtol=0).mean()),
             "as_of": str(TARGET_DATE.date()), "feature_start": str((TARGET_DATE - pd.Timedelta(days=LOOKBACK)).date()),
             "label_end_exclusive": str((TARGET_DATE + pd.Timedelta(days=HORIZON)).date()),
             "feature_calendar_days": LOOKBACK, "outcome_calendar_days": HORIZON,
             "external_customers": len(out), "isd_eligible_customers": int(out.interval_sd_days.notna().sum()),
             "status_filter": "Positive paid-event proxy. No status was interpreted without a codebook."}
    (RESULTS / "target_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Katcher's prediction cohort prepared: {len(out):,} customers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["source", "target"])
    RESULTS.mkdir(exist_ok=True)
    if parser.parse_args().dataset == "source":
        prepare_source()
    else:
        prepare_target()
