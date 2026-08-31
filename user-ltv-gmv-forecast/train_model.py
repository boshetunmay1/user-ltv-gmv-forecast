import glob
import os

import numpy as np
import pandas as pd

RUN_TAG = "no_seasonal_cutoffs"
MODEL = "catboost"       # lightgbm или catboost
VAL_CUTOFFS = [pd.Timestamp(d) for d in [
    "2025-12-09", "2025-12-23", "2026-01-06",
]]
DROP_COLS = ["target_gmv_30d", "cutoff", "user_id"]


def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def load_train():
    files = sorted(glob.glob("train_shard_*.parquet"))
    assert files, "Не найдены train_shard_*.parquet — сначала запустите feature_engineering.py"
    if len(files) != 21:
        print(f"ВНИМАНИЕ: найден {len(files)} шард(ов), ожидался 21. "
              f"Возможно, остались старые сезонные шарды — удалите train_shard_2025-01-*, train_shard_2025-02-*.")
    # reset_index() сохраняет user_id как колонку - нужен для выравнивания предсказаний при бленде
    return pd.concat([pd.read_parquet(f).reset_index() for f in files], ignore_index=True)


def make_model(n_estimators):
    if MODEL == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            objective="regression", n_estimators=n_estimators,
            learning_rate=0.03, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        )
    elif MODEL == "catboost":
        from catboost import CatBoostRegressor  # pip install catboost, если нет
        return CatBoostRegressor(
            loss_function="RMSE", iterations=n_estimators,
            learning_rate=0.03, depth=8, random_seed=42, verbose=100,
        )
    raise ValueError(f"Неизвестная модель: {MODEL}")


def fit_with_early_stopping(X_train, y_train, X_val, y_val):
    model = make_model(n_estimators=3000)
    if MODEL == "lightgbm":
        import lightgbm as lgb
        model.fit(
            X_train, np.log1p(y_train),
            eval_set=[(X_val, np.log1p(y_val))],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
        )
        best_iter = model.best_iteration_
    else:
        model.set_params(early_stopping_rounds=100)
        model.fit(X_train, np.log1p(y_train), eval_set=(X_val, np.log1p(y_val)))
        best_iter = model.get_best_iteration()
    return model, best_iter


def feature_importance(model, feature_cols):
    if MODEL == "lightgbm":
        values = model.feature_importances_
    else:
        values = model.get_feature_importance()
    return pd.Series(values, index=feature_cols).sort_values(ascending=False)


def main():
    train_full = load_train()
    feature_cols = [c for c in train_full.columns if c not in DROP_COLS]

    cutoffs_sorted = sorted(train_full["cutoff"].unique())
    val_cutoffs = [c for c in VAL_CUTOFFS if pd.Timestamp(c) in set(cutoffs_sorted)]
    missing = set(VAL_CUTOFFS) - set(val_cutoffs)
    if missing:
        print("Внимание: не найдены в шардах и пропущены:", sorted(missing))
    is_val = train_full["cutoff"].isin(val_cutoffs)

    X_train, y_train = train_full.loc[~is_val, feature_cols], train_full.loc[~is_val, "target_gmv_30d"]
    X_val, y_val = train_full.loc[is_val, feature_cols], train_full.loc[is_val, "target_gmv_30d"]

    print(f"[{MODEL}] Train: {X_train.shape} | Val: {X_val.shape}")
    print("Валидационные cutoff-ы:", [pd.Timestamp(c).date() for c in val_cutoffs])

    model, best_iter = fit_with_early_stopping(X_train, y_train, X_val, y_val)

    val_pred = np.expm1(model.predict(X_val))
    score = rmsle(y_val.values, val_pred)

    # сохраняем для бленда с секвенс-моделью (выравнивание по user_id + cutoff)
    pd.DataFrame({
        "user_id": train_full.loc[is_val, "user_id"].values,
        "cutoff": train_full.loc[is_val, "cutoff"].values,
        "pred_log": np.log1p(np.clip(val_pred, 0, None)),
    }).to_parquet(f"catboost_val_pred_{RUN_TAG}.parquet")

    print("\nRMSLE по каждому валидационному cutoff-у отдельно:")
    val_breakdown = pd.DataFrame({
        "cutoff": train_full.loc[is_val, "cutoff"].values,
        "y_true": y_val.values,
        "y_pred": val_pred,
    })
    for c, g in val_breakdown.groupby("cutoff"):
        c_score = rmsle(g["y_true"].values, g["y_pred"].values)
        print(f"  {pd.Timestamp(c).date()}: RMSLE = {c_score:.4f}  "
              f"(n={len(g)}, доля нулей факт={round((g['y_true'] == 0).mean(), 3)})")

    print("\n--- Ориентиры для сравнения (та же валидация, агрегат по всем cutoff-ам) ---")
    print(f"Доля нулевого таргета в валидации: {(y_val == 0).mean():.3f}")
    print(y_val.describe())
    print("\nСтатистика предсказаний модели:")
    print(pd.Series(val_pred).describe())

    baselines = {
        "всегда 0": np.zeros(len(y_val)),
        "константа = среднее y_train": np.full(len(y_val), y_train.mean()),
        "константа = expm1(mean(log1p(y_train)))": np.full(len(y_val), np.expm1(np.log1p(y_train).mean())),
        "персистентность (gmv_sum_30d как есть)": X_val["gmv_sum_30d"].values,
    }
    print("\nRMSLE бейзлайнов vs модели:")
    for name, pred in baselines.items():
        print(f"  {name}: {rmsle(y_val.values, pred):.4f}")
    print(f"  {MODEL} (наша модель): {score:.4f}  <-- лучшая итерация: {best_iter}")

    print("\nТоп-15 признаков по важности:")
    print(feature_importance(model, feature_cols).head(15))

    X_full, y_full = train_full[feature_cols], train_full["target_gmv_30d"]
    final_model = make_model(n_estimators=best_iter)
    final_model.fit(X_full, np.log1p(y_full))

    test = pd.read_parquet("test_features.parquet")
    pred = np.expm1(final_model.predict(test[feature_cols]))
    pred = np.clip(pred, 0, None)

    submission = pd.DataFrame({"user_id": test.index, "predict": pred})

    sample_path = "sample_submission.csv"
    if os.path.exists(sample_path):
        sample = pd.read_csv(sample_path)
        before = len(submission)
        submission = sample[["user_id"]].merge(submission, on="user_id", how="left")
        missing = submission["predict"].isna().sum()
        if missing:
            print(f"ВНИМАНИЕ: {missing} user_id из sample_submission не нашлись в наших предсказаниях — заполняю нулями")
        submission["predict"] = submission["predict"].fillna(0)
        assert len(submission) == len(sample), f"Строк {len(submission)}, а в sample_submission {len(sample)}"
        print(f"Сверка с sample_submission.csv пройдена: {before} -> {len(submission)} строк")
    else:
        print("sample_submission.csv не найден рядом со скриптом — сверка пропущена, полагаемся на df['user_id'].unique()")

    pd.DataFrame({
        "user_id": submission["user_id"].values,
        "pred_log": np.log1p(np.clip(submission["predict"].values, 0, None)),
    }).to_parquet(f"catboost_test_pred_{RUN_TAG}.parquet")

    assert len(submission) == 250_000, f"Ожидалось 250000 строк, получили {len(submission)}"
    out_name = f"submission_{RUN_TAG}.csv"
    submission.to_csv(out_name, index=False)
    print(f"\n{out_name} сохранён, строк:", len(submission))
    print(submission.head())
    print(submission["predict"].describe())


if __name__ == "__main__":
    main()