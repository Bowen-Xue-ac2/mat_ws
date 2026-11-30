"""Verify, audit and aggregate the original UCI Online Retail workbook."""
from collections import defaultdict, deque
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
ARCHIVE = "online+retail.zip"
WORKBOOK = "Online Retail.xlsx"
HASHES = {
    ARCHIVE: "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b",
    WORKBOOK: "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d",
}
COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
           "UnitPrice", "CustomerID", "Country"]
FOUR = ["recency_days", "frequency_invoices", "gross_gbp", "sku_breadth"]
ISD = "interval_sd_days"
CP = "campaign_percentage"
CORE = FOUR + [CP, ISD]
SNAPSHOT = pd.Timestamp("2011-12-10")
EARLY = pd.Timestamp("2011-07-01")
WINDOW_DAYS = 150


def output(frame, name, index=False):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / f"{name}.csv", index=index, float_format="%.12g")


def write_json(obj, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False),
                                          encoding="utf-8")


def read_source():
    for name, expected in HASHES.items():
        with (RAW / name).open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {name}")
    with ZipFile(RAW / ARCHIVE) as archive:
        info = archive.getinfo(WORKBOOK)
        with archive.open(info) as member:
            if file_digest(member, "sha256").hexdigest() != HASHES[WORKBOOK]:
                raise ValueError("Archive member and workbook do not match")
    with pd.ExcelFile(RAW / WORKBOOK, engine="openpyxl") as workbook:
        if workbook.sheet_names != ["Online Retail"]:
            raise ValueError(f"Unexpected worksheets: {workbook.sheet_names}")
        raw = workbook.parse(dtype=dict.fromkeys(
            ["InvoiceNo", "StockCode", "Description", "Country"], "string"))
    if list(raw) != COLUMNS or len(raw) != 541909:
        raise ValueError("Workbook row count or schema differs from the pinned source")
    return raw, info


def audit(raw, info):
    fields = pd.DataFrame({
        "field": raw.columns,
        "parsed_type": raw.dtypes.astype(str).to_numpy(),
        "missing_rows": raw.isna().sum().to_numpy(),
        "unique_observed": raw.nunique().to_numpy(),
    })
    fields["missing_pct_raw"] = fields["missing_rows"] * 100 / len(raw)
    output(fields, "source_schema")
    write_json({
        "citation": "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.",
        "dataset_id": 352, "doi": "10.24432/C5BW33",
        "catalog": "https://archive.ics.uci.edu/dataset/352/online+retail",
        "download_url": "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
        "download_route": "Download link clicked in existing signed-in UCI ego-browser session",
        "retrieved_date_local": "2026-11-30",
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_version": "UCI catalog record donated 2015-11-05; no release number displayed",
        "archive_member_timestamp": list(info.date_time), "archive_member_crc32": f"{info.CRC:08x}",
        "sha256": HASHES, "bytes": {name: (RAW / name).stat().st_size for name in HASHES},
        "workbook_sheet": "Online Retail", "rows": len(raw), "columns": list(raw),
        "first_transaction": str(raw["InvoiceDate"].min()),
        "last_transaction": str(raw["InvoiceDate"].max()),
    }, "source_manifest")


def classify(raw, drop_duplicates=True):
    # Compare all original parsed fields before any trimming or case normalization.
    exact_repeat = raw.duplicated(subset=COLUMNS, keep="first")
    df = raw.copy()
    for col in ("InvoiceNo", "StockCode", "Country"):
        df[col] = df[col].str.strip().replace("", pd.NA)
    df["StockCode"] = df.StockCode.str.upper()
    dates = pd.to_datetime(df.InvoiceDate, errors="coerce")
    q = pd.to_numeric(df.Quantity, errors="coerce")
    p = pd.to_numeric(df.UnitPrice, errors="coerce")
    ids = pd.to_numeric(df.CustomerID, errors="coerce")
    good_customer = ids.notna() & np.isfinite(ids) & ids.gt(0) & ids.mod(1).eq(0)
    df["CustomerID"] = ids.where(good_customer).astype("Int64")
    df["InvoiceDate"] = dates
    df["Quantity"], df["UnitPrice"] = q, p
    df["value_gbp"] = q * p

    standard_invoice = df.InvoiceNo.str.fullmatch(r"\d{6}", na=False)
    cancelled = df.InvoiceNo.str.startswith("C", na=False)
    cancellation_id = df.InvoiceNo.str.fullmatch(r"C\d{6}", na=False)
    # Conventional catalogue numbers plus observed gift merchandise SKU forms.
    goods = df.StockCode.str.fullmatch(r"(?:\d{5}[A-Z]*|DCGS[A-Z0-9]+|PADS)", na=False)
    good_values = np.isfinite(q) & np.isfinite(p) & q.mod(1).eq(0)
    negative = q.lt(0)
    valid_refund = (standard_invoice | cancellation_id) & goods & good_values & negative & p.gt(0)
    purchase = standard_invoice & goods & good_values & q.gt(0) & p.gt(0)
    valid_date = dates.notna() & dates.ge(pd.Timestamp("2010-12-01")) & dates.lt(SNAPSHOT)
    repeats = exact_repeat & drop_duplicates
    conditions = [repeats, ~valid_date, ~good_values, cancelled, negative, ~standard_invoice,
                  ~goods, q.eq(0), p.lt(0), p.eq(0), ~good_customer]
    reasons = ["exact_duplicate_repeat", "invalid_or_out_of_period_date", "invalid_numeric",
               "cancellation_invoice", "negative_quantity_other", "nonstandard_invoice",
               "non_merchandise_or_unverified_stock_code", "zero_quantity", "negative_unit_price",
               "zero_unit_price", "missing_or_invalid_customer_id"]
    df["purchase_flow"] = np.select([m.to_numpy(dtype=bool, na_value=False) for m in conditions],
                                    reasons, default="retained_identified_purchase")
    df["cancelled"] = cancelled
    df["valid_goods_return"] = valid_refund & valid_date & ~repeats
    df["valid_goods_purchase"] = purchase & valid_date & ~repeats
    df["transaction_class"] = np.select(
        [repeats, df.valid_goods_purchase, df.valid_goods_return, cancelled],
        ["exact_duplicate_repeat", "goods_purchase", "goods_return", "other_cancellation"],
        default="other_record")
    flags = {
        "exact_duplicate_repeat": exact_repeat,
        "rows_in_exact_duplicate_groups": raw.duplicated(subset=COLUMNS, keep=False),
        "repeated_invoice_stock_pair_after_exact_dedup": df.loc[~exact_repeat].duplicated(
            subset=["InvoiceNo", "StockCode"], keep=False).reindex(df.index, fill_value=False),
        "invoice_whitespace_normalized": raw.InvoiceNo.ne(raw.InvoiceNo.str.strip()).fillna(False),
        "stock_code_case_or_whitespace_normalized": raw.StockCode.ne(df.StockCode).fillna(False),
        "country_whitespace_normalized": raw.Country.ne(raw.Country.str.strip()).fillna(False),
        "missing_or_invalid_customer_id": ~good_customer,
        "missing_description": raw.Description.isna(),
        "bad_or_out_of_period_date": ~valid_date,
        "invalid_or_noninteger_numeric": ~good_values,
        "nonstandard_invoice_other_than_C": ~standard_invoice & ~cancelled,
        "missing_stock_code": df.StockCode.isna(),
        "non_merchandise_or_unverified_stock_code": ~goods,
        "invoice_begins_C": cancelled,
        "negative_quantity": negative, "zero_quantity": q.eq(0),
        "negative_unit_price": p.lt(0), "zero_unit_price": p.eq(0),
        "validated_goods_purchase": df.valid_goods_purchase,
        "validated_goods_purchase_missing_id": df.valid_goods_purchase & ~good_customer,
        "validated_goods_return": df.valid_goods_return,
        "validated_goods_return_unknown_id": df.valid_goods_return & ~good_customer,
        "non_C_validated_goods_return": df.valid_goods_return & ~cancelled,
    }
    return df, flags


def publish_cleaning(raw, tx, flags):
    n = len(raw)
    flags = {**flags, "raw_records": pd.Series(True, index=raw.index)}
    f = pd.Series({name: int(mask.sum()) for name, mask in flags.items()}, name="rows")
    output(f.to_frame().assign(pct_raw=f * 100 / n).rename_axis("flag"), "cleaning_flags", True)
    flow = tx.purchase_flow.value_counts().rename("rows")
    assert flow.sum() == n
    output(flow.to_frame().assign(pct_raw=flow * 100 / n).rename_axis("disposition"),
           "cleaning_flow", True)
    code_mask = flags["non_merchandise_or_unverified_stock_code"]
    codes = tx.loc[code_mask].groupby("StockCode", dropna=False).agg(
        rows=("InvoiceNo", "size"), sample_description=("Description", "first"))
    output(codes.sort_values("rows", ascending=False), "excluded_stock_codes", True)
    retained = tx.valid_goods_purchase & tx.CustomerID.notna()
    repeated_purchase = flags["exact_duplicate_repeat"] & tx.purchase_flow.eq("exact_duplicate_repeat")
    if repeated_purchase.any():
        no_drop, _ = classify(raw, drop_duplicates=False)
        comparison = []
        for treatment, table in [("exclude_exact_repeats", tx), ("retain_exact_repeats", no_drop)]:
            active = table.loc[table.valid_goods_purchase & table.CustomerID.notna()]
            comparison.append({"treatment": treatment, "purchase_rows": len(active),
                               "customers": active.CustomerID.nunique(),
                               "gross_gbp": active.value_gbp.sum()})
        output(pd.DataFrame(comparison), "duplicate_treatment")
    assert retained.sum() == int(flow["retained_identified_purchase"])


def match_returns(tx):
    """Allocate refund units FIFO to previously observed matching purchases."""
    known = tx.CustomerID.notna()
    returns = tx.loc[known & tx.valid_goods_return].copy()
    sales = tx.loc[known & tx.valid_goods_purchase].copy()
    keys = ["CustomerID", "StockCode", "price_key"]
    for frame in (returns, sales):
        frame["price_key"] = frame.UnitPrice.round(6)
    possible = pd.MultiIndex.from_frame(returns[keys]).unique()
    candidates = sales.loc[pd.MultiIndex.from_frame(sales[keys]).isin(possible)]
    events = pd.concat([candidates.assign(is_return=False), returns.assign(is_return=True)])
    events = events.sort_values(["InvoiceDate", "is_return"], kind="stable")
    remaining = defaultdict(deque)
    allocated = {}
    for row in events.itertuples():
        key = (row.CustomerID, row.StockCode, row.price_key)
        lots = remaining[key]
        qty = int(abs(row.Quantity))
        if not row.is_return:
            lots.append([row.InvoiceDate, qty])
            continue
        matched = 0
        # At identical times, a purchase cannot be proven to precede the return.
        while qty and lots and lots[0][0] < row.InvoiceDate:
            take = min(qty, lots[0][1])
            matched += take
            qty -= take
            lots[0][1] -= take
            if lots[0][1] == 0:
                lots.popleft()
        allocated[row.Index] = matched
    returns["matched_units"] = pd.Series(allocated, dtype="int64").reindex(returns.index).fillna(0)
    returns["matched_refund_gbp"] = returns.matched_units * returns.UnitPrice
    returns["unmatched_refund_gbp"] = (-returns.value_gbp - returns.matched_refund_gbp).clip(lower=0)
    assert (returns.matched_units <= -returns.Quantity).all()
    summary = returns.groupby("CustomerID").agg(
        return_lines=("InvoiceNo", "size"), return_invoices=("InvoiceNo", "nunique"),
        observed_return_gbp=("value_gbp", lambda values: -values.sum()),
        matched_return_gbp=("matched_refund_gbp", "sum"),
        unmatched_return_gbp=("unmatched_refund_gbp", "sum"))
    output(pd.DataFrame([{
        "identified_return_lines": len(returns),
        "matched_any_lines": int(returns.matched_units.gt(0).sum()),
        "fully_matched_lines": int(returns.matched_units.eq(-returns.Quantity).sum()),
        "observed_gbp": float(-returns.value_gbp.sum()),
        "matched_gbp": float(returns.matched_refund_gbp.sum()),
        "unmatched_gbp": float(returns.unmatched_refund_gbp.sum()),
    }]), "return_matching")
    return summary


def customer_features(purchases, snapshot, window_days=None):
    valid = purchases.InvoiceDate.lt(snapshot) & purchases.CustomerID.notna()
    if window_days is not None:
        valid &= purchases.InvoiceDate.ge(snapshot - pd.Timedelta(days=window_days))
    rows = purchases.loc[valid]
    customers = rows.groupby("CustomerID").agg(
        frequency_invoices=("InvoiceNo", "nunique"), gross_gbp=("value_gbp", "sum"),
        sku_breadth=("StockCode", "nunique"), first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"), purchase_lines=("InvoiceNo", "size"),
        purchase_units=("Quantity", "sum"))
    customers["recency_days"] = (snapshot - customers.last_purchase.dt.normalize()).dt.days
    purchase_days = rows[["CustomerID"]].assign(day=rows.InvoiceDate.dt.normalize())
    purchase_days = purchase_days.drop_duplicates().sort_values(["CustomerID", "day"])
    purchase_days["gap"] = purchase_days.groupby("CustomerID").day.diff().dt.days
    gaps = purchase_days.groupby("CustomerID").agg(
        distinct_purchase_days=("day", "size"), mean_interval_days=("gap", "mean"),
        interval_sd_days=("gap", "std"))
    customers = customers.join(gaps).sort_index()
    customers[CP] = np.nan
    assert customers[ISD].notna().eq(customers.distinct_purchase_days.ge(3)).all()
    assert customers[FOUR].notna().all().all()
    return customers, purchase_days


def describe(data, columns):
    v = data[columns]
    result = v.describe(percentiles=[.01, .05, .25, .50, .75, .95, .99, .999]).T
    result["skewness"] = v.skew()
    result["excess_kurtosis"] = v.kurt()
    result["missing"] = v.isna().sum()
    return result


def eda(tx, customers, gaps):
    observed = tx.loc[~tx.purchase_flow.eq("exact_duplicate_repeat")]
    observed = observed.assign(month=observed.InvoiceDate.dt.to_period("M"))
    purchases = observed.loc[observed.valid_goods_purchase]
    returned = observed.loc[observed.valid_goods_return]
    baskets = purchases.groupby(["InvoiceNo", "month"], observed=True).agg(
        lines=("StockCode", "size"), units=("Quantity", "sum"),
        distinct_skus=("StockCode", "nunique"), gross_gbp=("value_gbp", "sum")).reset_index()
    months = observed.groupby("month").agg(
        observed_lines=("InvoiceNo", "size"), cancellation_lines=("cancelled", "sum"),
        return_lines=("valid_goods_return", "sum"))
    month_cancellations = observed.loc[observed.cancelled].groupby("month").InvoiceNo.nunique()
    months["cancellation_invoices"] = month_cancellations.reindex(months.index, fill_value=0)
    sale_months = purchases.groupby("month").agg(
        purchase_lines=("InvoiceNo", "size"), purchase_invoices=("InvoiceNo", "nunique"),
        purchase_units=("Quantity", "sum"), gross_gbp=("value_gbp", "sum"),
        purchasing_known_customers=("CustomerID", "nunique"))
    return_value = -returned.groupby("month").value_gbp.sum()
    months = months.join(sale_months).join(return_value.rename("observed_goods_return_gbp"))
    months["partial_month"] = months.index == SNAPSHOT.to_period("M")
    output(months, "transactions_monthly", True)
    active_months = purchases.loc[purchases.CustomerID.notna()].groupby(["month", "CustomerID"]).agg(
        gross_gbp=("value_gbp", "sum"), invoices=("InvoiceNo", "nunique"))
    monthly_customer = active_months.groupby("month").agg(
        active_customers=("invoices", "size"), median_gross_gbp=("gross_gbp", "median"),
        mean_gross_gbp=("gross_gbp", "mean"), median_invoices=("invoices", "median"),
        repeat_invoice_share=("invoices", lambda values: values.gt(1).mean()))
    monthly_customer["partial_month"] = monthly_customer.index == SNAPSHOT.to_period("M")
    output(monthly_customer, "customers_monthly", True)
    for keys, name in [(["Country"], "transactions_country"), (["StockCode"], "transactions_sku")]:
        totals = purchases.groupby(keys, dropna=False).agg(
            purchase_lines=("InvoiceNo", "size"), purchase_invoices=("InvoiceNo", "nunique"),
            purchase_units=("Quantity", "sum"), gross_gbp=("value_gbp", "sum"))
        output(totals.sort_values("gross_gbp", ascending=False), name, True)
    returns_country = observed.groupby("Country", dropna=False).agg(
        records=("InvoiceNo", "size"), cancellation_lines=("cancelled", "sum"),
        goods_return_lines=("valid_goods_return", "sum"))
    output(returns_country, "returns_country", True)
    output(describe(observed, ["Quantity", "UnitPrice", "value_gbp"]), "transaction_distribution", True)
    output(describe(purchases, ["Quantity", "UnitPrice", "value_gbp"]), "purchase_line_distribution", True)
    output(describe(baskets, ["lines", "units", "distinct_skus", "gross_gbp"]), "basket_distribution", True)
    tail = purchases.value_gbp.quantile(.999)
    output(pd.DataFrame([{"p99_9_gross_gbp": tail, "lines_above_threshold": int(purchases.value_gbp.gt(tail).sum()),
                          "pct_of_raw_rows": purchases.value_gbp.gt(tail).sum() * 100 / len(tx),
                          "maximum_gross_gbp": purchases.value_gbp.max(),
                          "lines_removed_for_extreme_value": 0}]), "transaction_extreme_values")
    output(describe(gaps, ["gap"]), "purchase_gap_distribution", True)
    customer_cols = FOUR + [ISD, "mean_interval_days", "distinct_purchase_days",
                           "partial_net_gbp", "observed_return_gbp"]
    output(describe(customers, customer_cols), "customer_distribution", True)
    output(customers[FOUR + [ISD]].corr(), "feature_correlation_pearson", True)
    output(customers[FOUR + [ISD]].corr(method="spearman"), "feature_correlation_spearman", True)
    output(customers[FOUR + [ISD]].notna().astype(int).T @
           customers[FOUR + [ISD]].notna().astype(int), "feature_correlation_pair_counts", True)
    value = customers.gross_gbp.sort_values(ascending=False)
    shares = [{"top_customer_pct": pct, "customers": int(np.ceil(len(value) * pct / 100)),
               "gross_share": value.head(int(np.ceil(len(value) * pct / 100))).sum() / value.sum()}
              for pct in [1, 5, 10, 20]]
    output(pd.DataFrame(shares), "customer_spend_concentration")
    output(customers.groupby(customers[ISD].notna()).agg(
        customers=("gross_gbp", "size"), median_recency=("recency_days", "median"),
        median_frequency=("frequency_invoices", "median"), median_gross=("gross_gbp", "median"),
        median_breadth=("sku_breadth", "median")), "interval_eligibility", True)
    output(pd.DataFrame({"feature": CORE, "available": customers[CORE].notna().sum().to_numpy(),
                         "unavailable": customers[CORE].isna().sum().to_numpy(),
                         "pct_unavailable": customers[CORE].isna().mean().to_numpy() * 100}),
           "feature_availability")
    return months, baskets, purchases, observed


def prepare():
    raw, info = read_source()
    audit(raw, info)
    tx, flags = classify(raw)
    publish_cleaning(raw, tx, flags)
    sales = tx.loc[tx.valid_goods_purchase].copy()
    customers, gaps = customer_features(sales, SNAPSHOT)
    matched = match_returns(tx)
    output(pd.DataFrame([{"known_return_customers": len(matched),
                          "return_customers_without_valid_purchase": len(matched.index.difference(customers.index))}]),
           "return_customer_coverage")
    customers = customers.join(matched).fillna(dict.fromkeys(matched.columns, 0))
    cancellations = tx.loc[tx.cancelled & tx.CustomerID.notna() &
                           ~tx.purchase_flow.eq("exact_duplicate_repeat")].groupby("CustomerID").agg(
        cancellation_invoices=("InvoiceNo", "nunique"))
    customers = customers.join(cancellations).fillna({"cancellation_invoices": 0})
    customers["partial_net_gbp"] = customers.gross_gbp - customers.matched_return_gbp
    assert customers.partial_net_gbp.min() >= -1e-7
    output(customers, "customer_features", True)
    months, baskets, purchases, observed = eda(tx, customers, gaps)
    early, _ = customer_features(sales, EARLY, WINDOW_DAYS)
    late, _ = customer_features(sales, SNAPSHOT, WINDOW_DAYS)
    cache = RESULTS / "prepared"
    cache.mkdir(exist_ok=True)
    for name, frame in [("customers", customers), ("early", early), ("late", late),
                        ("months", months), ("baskets", baskets),
                        ("purchases", purchases[["Quantity", "UnitPrice", "value_gbp"]]),
                        ("observed", observed[["Quantity", "UnitPrice"]])]:
        frame.to_pickle(cache / f"{name}.pkl")
    print(f"Prepared {len(raw):,} rows and {len(customers):,} customer profiles", flush=True)


if __name__ == "__main__":
    prepare()
