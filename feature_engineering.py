import gc
import glob

import numpy as np
import pandas as pd

DATA_PATH = "путь"
WINDOWS = [7, 14, 30, 60, 90, 180]
HORIZON = 30
CUTOFFS = sorted(pd.date_range("2025-04-01", "2026-01-14", freq="7D"))
FINAL_CUTOFF = pd.Timestamp("2026-02-13")

DTYPE_MAP = {
    "search": "int8", "cat": "int8",
    "has_search_to_cart": "int8", "has_search_to_ord": "int8",
    "has_cat_to_cart": "int8", "has_cat_to_ord": "int8",
    "search_to_cart": "int32", "search_to_ord": "int32",
    "cat_to_cart": "int32", "cat_to_ord": "int32",
    "to_cart": "int32", "to_ord": "int32", "searches": "int32",
    "user_id": "int32",
    "gmv_search": "float32", "gmv_cat": "float32", "gmv": "float32",
}


# 1. Загрузка
def load_data(path):
    df = pd.read_parquet(path)
    df["event_date"] = pd.to_datetime(df["event_date"]).astype("datetime64[ns]")
    assert df["event_date"].dtype == np.dtype("datetime64[ns]"), df["event_date"].dtype
    for col, dtype in DTYPE_MAP.items():
        df[col] = df[col].astype(dtype)
    gc.collect()

    df = df.sort_values(["event_date", "user_id"]).reset_index(drop=True)
    gc.collect()
    print(f"Память после загрузки: {df.memory_usage(deep=True).sum() / 1024**2:.0f} МБ")
    return df


# 2. Календарные признаки
def _overlaps(a_start, a_end, b_start, b_end):
    return (a_start <= b_end) and (a_end >= b_start)


def calendar_flags(target_start, target_end):
    flags = {"has_valentine": 0, "has_defenders_day": 0,
             "has_womens_day": 0, "has_new_year_dip": 0}
    for year in {target_start.year - 1, target_start.year, target_end.year}:
        point_holidays = {
            "has_valentine": pd.Timestamp(year, 2, 14),
            "has_defenders_day": pd.Timestamp(year, 2, 23),
            "has_womens_day": pd.Timestamp(year, 3, 8),
        }
        for name, date in point_holidays.items():
            if _overlaps(target_start, target_end, date, date):
                flags[name] = 1
        ny_start, ny_end = pd.Timestamp(year, 12, 25), pd.Timestamp(year + 1, 1, 10)
        if _overlaps(target_start, target_end, ny_start, ny_end):
            flags["has_new_year_dip"] = 1
    return flags


# 3. Признаки на cutoff-дату — теперь принимает готовые last_seen/first_seen
def build_features_for_cutoff(df_sorted, dates_arr, all_user_ids, cutoff, hi,
                               global_first_seen, last_seen, last_purchase, windows=WINDOWS):
    feats = pd.DataFrame(index=pd.Index(all_user_ids, name="user_id"))
    platform_gmv_30d, platform_users_30d = 0.0, 0

    for w in windows:
        start = cutoff - pd.Timedelta(days=w)
        lo = np.searchsorted(dates_arr[:hi], np.datetime64(start), side="right")
        sub = df_sorted.iloc[lo:hi]

        agg = sub.groupby("user_id").agg(
            gmv_sum=("gmv", "sum"),
            to_ord_sum=("to_ord", "sum"),
            to_cart_sum=("to_cart", "sum"),
            searches_sum=("searches", "sum"),
            active_days=("event_date", "count"),
        ).add_suffix(f"_{w}d")
        feats = feats.join(agg, how="left")

        if w == 30:
            platform_gmv_30d = sub["gmv"].sum() / 30
            platform_users_30d = sub["user_id"].nunique()

        if w == 90:
            channel = sub.groupby("user_id")["search_to_ord"].sum().rename("search_to_ord_sum_90d")
            feats = feats.join(channel, how="left")

        del sub, agg

    feats = feats.fillna(0)

    feats["recency_days"] = (cutoff - last_seen.reindex(feats.index)).dt.days
    feats["recency_days"] = feats["recency_days"].fillna(9999)

    feats["recency_purchase_days"] = (cutoff - last_purchase.reindex(feats.index)).dt.days
    feats["recency_purchase_days"] = feats["recency_purchase_days"].fillna(9999)  # ни разу не покупал

    feats["tenure_days"] = (cutoff - global_first_seen.reindex(feats.index)).dt.days
    feats["tenure_days"] = feats["tenure_days"].fillna(0).clip(lower=0)  # юзера ещё не было

    feats["trend_ratio"] = feats["gmv_sum_14d"] / (feats["gmv_sum_30d"] - feats["gmv_sum_14d"] + 1)
    feats["conv_cart_to_ord_90d"] = feats["to_ord_sum_90d"] / (feats["to_cart_sum_90d"] + 1)

    # положил в корзину, но не купил за последние 30 дней
    feats["cart_abandonment_30d"] = (feats["to_cart_sum_30d"] - feats["to_ord_sum_30d"]) / (feats["to_cart_sum_30d"] + 1)
    # типичный чек на длинном окне устойчивее к случайным колебаниям
    feats["avg_check_180d"] = feats["gmv_sum_180d"] / (feats["to_ord_sum_180d"] + 1)
    # через какой канал юзер обычно покупает: Поиск vs Каталог
    feats["search_order_share_90d"] = feats["search_to_ord_sum_90d"] / (feats["to_ord_sum_90d"] + 1)

    feats["platform_avg_daily_gmv_30d"] = platform_gmv_30d
    feats["platform_active_users_30d"] = platform_users_30d

    target_start, target_end = cutoff + pd.Timedelta(days=1), cutoff + pd.Timedelta(days=HORIZON)
    for name, val in calendar_flags(target_start, target_end).items():
        feats[name] = val

    feats["cutoff"] = cutoff
    return feats


def build_target(df_sorted, dates_arr, all_user_ids, cutoff, horizon=HORIZON):
    lo = np.searchsorted(dates_arr, np.datetime64(cutoff), side="right")
    hi = np.searchsorted(dates_arr, np.datetime64(cutoff + pd.Timedelta(days=horizon)), side="right")
    sub = df_sorted.iloc[lo:hi]
    y = sub.groupby("user_id")["gmv"].sum()
    return y.reindex(all_user_ids, fill_value=0)


# 4. Основной цикл: один инкрементальный проход + запись шардов на диск
def main():
    df = load_data(DATA_PATH)
    dates_arr = df["event_date"].to_numpy(dtype="datetime64[ns]")
    all_user_ids = df["user_id"].unique()

    global_first_seen = df.groupby("user_id")["event_date"].min()

    last_seen_state = pd.Series(pd.NaT, index=all_user_ids, dtype="datetime64[ns]")
    last_purchase_state = pd.Series(pd.NaT, index=all_user_ids, dtype="datetime64[ns]")
    prev_hi = 0

    for c in CUTOFFS:
        hi = np.searchsorted(dates_arr, np.datetime64(c), side="right")

        new_chunk = df.iloc[prev_hi:hi]
        if len(new_chunk):
            chunk_last_seen = new_chunk.groupby("user_id")["event_date"].max()
            last_seen_state.loc[chunk_last_seen.index] = chunk_last_seen.values

            purchase_chunk = new_chunk[new_chunk["to_ord"] > 0]
            if len(purchase_chunk):
                chunk_last_purchase = purchase_chunk.groupby("user_id")["event_date"].max()
                last_purchase_state.loc[chunk_last_purchase.index] = chunk_last_purchase.values
        prev_hi = hi

        X = build_features_for_cutoff(df, dates_arr, all_user_ids, c, hi,
                                       global_first_seen, last_seen_state, last_purchase_state)
        y = build_target(df, dates_arr, all_user_ids, c)
        X["target_gmv_30d"] = y.reindex(X.index).values

        out_path = f"train_shard_{c.date()}.parquet"
        X.to_parquet(out_path)
        print(c.date(), "-> сохранено:", out_path,
              "| нулевой таргет:", round((X["target_gmv_30d"] == 0).mean(), 3))

        del X, y, new_chunk
        gc.collect()

    hi = np.searchsorted(dates_arr, np.datetime64(FINAL_CUTOFF), side="right")
    new_chunk = df.iloc[prev_hi:hi]
    if len(new_chunk):
        chunk_last_seen = new_chunk.groupby("user_id")["event_date"].max()
        last_seen_state.loc[chunk_last_seen.index] = chunk_last_seen.values

        purchase_chunk = new_chunk[new_chunk["to_ord"] > 0]
        if len(purchase_chunk):
            chunk_last_purchase = purchase_chunk.groupby("user_id")["event_date"].max()
            last_purchase_state.loc[chunk_last_purchase.index] = chunk_last_purchase.values

    X_test = build_features_for_cutoff(df, dates_arr, all_user_ids, FINAL_CUTOFF, hi,
                                        global_first_seen, last_seen_state, last_purchase_state)
    X_test.to_parquet("test_features.parquet")
    print("\nПризнаки для финального прогноза сохранены:", X_test.shape)

    print("\nГотово. Обучающие шарды: train_shard_*.parquet")
    print("Склейте их в НОВОЙ (чистой) сессии перед обучением модели:")
    print('  files = sorted(glob.glob("train_shard_*.parquet"))')
    print('  train_full = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)')


if __name__ == "__main__":
    main()