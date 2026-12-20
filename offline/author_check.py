"""Read-only check of author H14 features and frozen models against reference.
Feature block follows tauto_catboost_v3_h14_rigorous.ipynb, cell 4.
No network, CatBoost fit or runtime notebook execution.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from backend.data import activate,COLUMNS
from backend.reference import linked,START,END,target
from backend.storage import ROOT

TRAIN_END = pd.Timestamp("2026-06-01")
HORIZON_DAYS = 14

def transform(df):
    df["day"] = df.created_dttm.dt.floor("D")
    df["subscription_flg"] = df["subscription_flg"].fillna("Missing").astype(str)
    df["gender_cd"] = df["gender_cd"].fillna("Missing").astype(str)
    df["order_make_code"] = df["order_make_code"].fillna("MISSING").astype(str)
    df["order_model_code"] = df["order_model_code"].fillna("MISSING").astype(str)
    df["source_origin_nm"] = df["source_origin_nm"].fillna("MISSING").astype(str)

    df["has_make"] = (df["order_make_code"] != "MISSING").astype(int)
    df["has_model"] = (df["order_model_code"] != "MISSING").astype(int)
    df["is_haval"] = (df["order_make_code"] == "Haval").astype(int)

    df["income_missing"] = df["monthly_income_amt"].isna().astype(int)
    df["is_zero_income"] = (df["monthly_income_amt"] == 0).astype(int)
    df["income_log"] = np.log1p(df["monthly_income_amt"].fillna(0).clip(lower=0))

    df["is_zero_tx"] = (df["avg_transactions_count"] == 0).astype(int)
    df["tx_log"] = np.log1p(df["avg_transactions_count"].fillna(0).clip(lower=0))
    df["income_per_tx"] = df["monthly_income_amt"].fillna(0) / (df["avg_transactions_count"].fillna(0) + 1.0)
    df["tx_per_age"] = df["avg_transactions_count"].fillna(0) / df["round_age"].clip(lower=18)

    df["created_hour"] = df["created_dttm"].dt.hour
    df["created_dow"] = df["created_dttm"].dt.dayofweek
    df["is_weekend"] = (df["created_dow"] >= 5).astype(int)
    df["is_working_hours"] = df["created_hour"].between(9, 18).astype(int)
    df["is_night_submit"] = ((df["created_hour"] <= 5) | (df["created_hour"] >= 22)).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["created_hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["created_hour"] / 24.0)

    df["make_model"] = df["order_make_code"] + "_" + df["order_model_code"]
    df["sub_x_make"] = df["subscription_flg"] + "_" + df["order_make_code"]
    df["sub_x_has_make"] = df["subscription_flg"] + "_" + df["has_make"].astype(str)

    daily_total = df.groupby("day").size().asfreq("D", fill_value=0)
    load_7d = daily_total.rolling(7, min_periods=1).sum().shift(1)
    load_14d = daily_total.rolling(14, min_periods=1).sum().shift(1)
    load_30d = daily_total.rolling(30, min_periods=1).sum().shift(1)

    df["platform_load_7d"] = df["day"].map(load_7d).fillna(0)
    df["platform_load_14d"] = df["day"].map(load_14d).fillna(0)
    df["load_ratio_7_to_14"] = df["platform_load_7d"] / (df["platform_load_14d"] / 2.0 + 1.0)

    def add_causal_group_stats(frame, col, prefix, prior_weight=20.0):
        global_prior = frame.loc[frame["created_dttm"] < TRAIN_END, "target"].mean()
        all_days = pd.date_range(frame["day"].min(), frame["day"].max(), freq="D")
        agg = frame.groupby(["day", col])["target"].agg(["count", "sum"]).unstack(fill_value=0)
        cnt = agg["count"].reindex(all_days, fill_value=0)
        deals = agg["sum"].reindex(all_days, fill_value=0)

        recent_cnt_30 = cnt.rolling(30, min_periods=1).sum().shift(1)
        recent_share_30 = recent_cnt_30.div(load_30d.reindex(all_days).replace(0, np.nan), axis=0).fillna(0)

        lag = HORIZON_DAYS + 1
        past_cnt_90 = cnt.rolling(90, min_periods=1).sum().shift(lag).fillna(0)
        past_deals_90 = deals.rolling(90, min_periods=1).sum().shift(lag).fillna(0)
        past_cr_90 = (past_deals_90 + prior_weight * global_prior) / (past_cnt_90 + prior_weight)

        keys = pd.MultiIndex.from_arrays([frame["day"], frame[col]])
        frame[f"{prefix}_share_30d"] = recent_share_30.stack().reindex(keys).values
        frame[f"{prefix}_past_cr_90d"] = past_cr_90.stack().reindex(keys).values
        frame[f"{prefix}_vol_30d"] = recent_cnt_30.stack().reindex(keys).fillna(0).values
        return frame

    df = add_causal_group_stats(df, "order_make_code", "make", prior_weight=20.0)
    df = add_causal_group_stats(df, "make_model", "model", prior_weight=15.0)

    df = df.sort_values(["client_id", "created_dttm", "order_num"]).reset_index(drop=True)
    grp = df.groupby("client_id", sort=False)

    df["prior_orders_cnt"] = grp.cumcount()
    prev_created = grp["created_dttm"].shift(1)
    prev_canceled = grp["canceled_dttm"].shift(1)
    prev_completed = grp["completed_dttm"].shift(1)
    prev_make = grp["order_make_code"].shift(1)

    df["days_since_prev_order"] = ((df["created_dttm"] - prev_created).dt.total_seconds() / 86400.0).fillna(-1.0)
    df["prev_canceled_before_t0"] = ((prev_canceled.notna()) & (prev_canceled < df["created_dttm"])).astype(int)
    df["prev_completed_before_t0"] = ((prev_completed.notna()) & (prev_completed < df["created_dttm"])).astype(int)
    df["days_since_prev_cancel"] = np.where(df["prev_canceled_before_t0"] == 1, (df["created_dttm"] - prev_canceled).dt.total_seconds() / 86400.0, -1.0)
    df["prev_lifetime_days"] = np.where(df["prev_canceled_before_t0"] == 1, (prev_canceled - prev_created).dt.total_seconds() / 86400.0, -1.0)
    df["client_prior_missing_cnt"] = grp["has_make"].transform(lambda s: (1 - s).cumsum().shift(1).fillna(0))

    conds = [
        df["prior_orders_cnt"] == 0,
        (prev_make == "MISSING") & (df["order_make_code"] != "MISSING"),
        (prev_make == "MISSING") & (df["order_make_code"] == "MISSING"),
        (prev_make != "MISSING") & (df["order_make_code"] == "MISSING"),
        (prev_make == df["order_make_code"]),
    ]
    df["make_transition"] = np.select(conds, ["FIRST", "MISSING_TO_MAKE", "MISSING_TO_MISSING", "MAKE_TO_MISSING", "SAME_MAKE"], default="DIFF_MAKE")
    df["is_missing_to_make"] = (df["make_transition"] == "MISSING_TO_MAKE").astype(int)
    return df


def check():
    ds=activate()
    verified=linked(ds)
    df=ds.x.assign(target=target(ds.x)).rename(columns={v:k for k,v in COLUMNS.items()})
    for k in ('order_make_code','order_model_code'):
        df[k]=df[k].astype(object)
    for k in ("monthly_income_amt","round_age","avg_transactions_count"):
        df[k]=pd.to_numeric(df[k],errors="coerce").astype(float)
    data=transform(df)
    calibration=data[data.created_dttm.between('2026-07-05','2026-07-20',inclusive='left')]
    test=data[data.created_dttm.between(START,END,inclusive='left')]
    assert len(test)==3805 and test.target.sum()==315
    results={}
    for track in 'AB':
        m=CatBoostClassifier()
        m.load_model(str(ROOT/'models/catboost'/f'catboost_h14_track{track}.cbm'))
        def logits(part):
            prob=m.predict_proba(part[m.feature_names_],thread_count=2)[:,1].clip(1e-6,1-1e-6)
            return np.log(prob/(1-prob)).reshape(-1,1)
        # Match the author's separate July calibration, never use test outcomes for fitting.
        platt=LogisticRegression(C=1e4).fit(logits(calibration),calibration.target)
        out=platt.predict_proba(logits(test))[:,1]
        diff=np.abs(out-verified.loc[test.order_num,track].to_numpy())
        results[track]=int((diff<=0.000050001).sum())
        print(track,len(diff),'match at 4 decimals:',results[track],'mae',diff.mean(),'max',diff.max())
    assert results == {"A":3805,"B":3805}, "Reference mismatch"
    return results
if __name__=='__main__':
    check()
