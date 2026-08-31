import gc
import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA_PATH = "путь"

SEQ_LEN = 365
HIDDEN = 128
NUM_LAYERS = 1
STATIC_DIM = 128
DROPOUT = 0.1
EPOCHS = 8
LR = 1e-3
BATCH = 1024

CUTOFF_STRIDE = 2
N_SEEDS = 1
EPOCH_AVG = 3
FINAL_FIT_ALL = True
MAKE_SUBMISSION = True
RUN_TAG = "seq_len365"

VAL_CUTOFF = None
HORIZON = 30
FINAL_CUTOFF = pd.Timestamp("2026-02-13")
START_DATE = pd.Timestamp("2025-01-01")
N_DAYS = 409

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def build_dense_tensor(user_ids):
    df = pd.read_parquet(DATA_PATH)
    df["event_date"] = pd.to_datetime(df["event_date"]).astype("datetime64[ns]")

    u_map = pd.Series(np.arange(len(user_ids), dtype=np.int32), index=user_ids)
    ui = u_map.reindex(df["user_id"].to_numpy()).to_numpy()
    di = (df["event_date"].to_numpy() - np.datetime64(START_DATE)).astype("timedelta64[D]").astype(np.int32)
    pos = di + SEQ_LEN

    X = np.zeros((len(user_ids), SEQ_LEN + N_DAYS, 9), dtype=np.float16)
    specs = [("gmv_search", True), ("gmv_cat", True), ("search_to_cart", True),
             ("search_to_ord", True), ("cat_to_cart", True), ("cat_to_ord", True),
             ("searches", True), ("search", False), ("cat", False)]
    for k, (col, use_log) in enumerate(specs):
        vals = df[col].to_numpy(np.float32)
        if use_log:
            vals = np.log1p(vals)
        X[ui, pos, k] = vals.astype(np.float16)
        del vals
        gc.collect()

    del df, ui, di, pos
    gc.collect()
    print(f"Плотный тензор: {X.shape}, {X.nbytes / 1024**3:.2f} ГБ")
    return X


def load_static_and_target(user_ids):
    files = sorted(glob.glob("train_shard_*.parquet"))
    assert files, "Не найдены train_shard_*.parquet"
    cutoffs, statics, targets, static_cols = [], [], [], None
    for f in files:
        sh = pd.read_parquet(f)
        c = pd.Timestamp(sh["cutoff"].iloc[0])
        sh = sh.reindex(user_ids)
        if static_cols is None:
            static_cols = [x for x in sh.columns if x not in ("cutoff", "target_gmv_30d")]
        cutoffs.append(c)
        statics.append(sh[static_cols].to_numpy(np.float32))
        targets.append(sh["target_gmv_30d"].to_numpy(np.float32))
        del sh
    print(f"Загружено срезов: {len(cutoffs)} ({cutoffs[0].date()} .. {cutoffs[-1].date()})")
    return cutoffs, np.stack(statics), np.stack(targets), static_cols


def signed_log1p(a):
    return np.sign(a) * np.log1p(np.abs(a))


def split_cutoffs(cutoffs):
    """Эмбарго: обучающие срезы не должны перекрываться целевым окном с валидационным."""
    idx = list(range(len(cutoffs)))[::CUTOFF_STRIDE]

    if VAL_CUTOFF is None:
        val_i = len(cutoffs) - 1          # последний срез — ближайший по времени к тесту
    else:
        val_idx = [i for i in range(len(cutoffs)) if cutoffs[i] == VAL_CUTOFF]
        assert val_idx, (f"Срез {VAL_CUTOFF.date()} не найден. Доступны: "
                         f"{[str(c.date()) for c in cutoffs[-5:]]}")
        val_i = val_idx[0]
    val_cutoff = cutoffs[val_i]

    # окно обучающего среза (c, c+30] не должно заходить за валидационный срез
    last_allowed = val_cutoff - pd.Timedelta(days=HORIZON)
    train_idx = [i for i in idx if cutoffs[i] <= last_allowed]
    post_idx = [i for i in idx if cutoffs[i] > last_allowed and i != val_i]

    print(f"Валидация: {val_cutoff.date()} (окно {(val_cutoff + pd.Timedelta(days=1)).date()} .. "
          f"{(val_cutoff + pd.Timedelta(days=HORIZON)).date()})")
    print(f"Эмбарго: обучающие срезы <= {last_allowed.date()} | "
          f"train={len(train_idx)}, val=1, отложено эмбарго={len(post_idx)}")
    return np.array(train_idx), val_i, np.array(post_idx)


# ============================ модель ============================
class SeqNet(nn.Module):
    def __init__(self, n_seq_feat, n_static):
        super().__init__()
        self.seq_proj = nn.Linear(n_seq_feat, 64 if HIDDEN <= 128 else 128)
        self.gru = nn.GRU(self.seq_proj.out_features, HIDDEN, num_layers=NUM_LAYERS,
                          batch_first=True, dropout=DROPOUT if NUM_LAYERS > 1 else 0.0)
        self.static_net = nn.Sequential(
            nn.Linear(n_static, STATIC_DIM), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(STATIC_DIM, STATIC_DIM), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(HIDDEN * 2 + STATIC_DIM, 256), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(256, 1),
        )

    def forward(self, x_seq, x_static):
        out, h_last = self.gru(self.seq_proj(x_seq))
        z = torch.cat([h_last[-1], out.mean(dim=1), self.static_net(x_static)], dim=1)
        return self.head(z).squeeze(1)


# ============================ обучение ============================
def run_epoch(model, opt, scaler, X, static, target, day_end, pairs):
    model.train()
    offsets = np.arange(-SEQ_LEN + 1, 1, dtype=np.int32)
    losses, n_seen = 0.0, 0
    order = np.random.permutation(len(pairs))
    for start in range(0, len(order), BATCH):
        sel = order[start:start + BATCH]
        c_idx, u_idx = pairs[sel, 0], pairs[sel, 1]
        pos = day_end[c_idx][:, None] + offsets[None, :] + SEQ_LEN
        x_seq = torch.from_numpy(X[u_idx[:, None], pos].astype(np.float32)).to(DEVICE)
        x_static = torch.from_numpy(static[c_idx, u_idx]).to(DEVICE)
        y = torch.from_numpy(np.log1p(target[c_idx, u_idx])).to(DEVICE)

        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            loss = nn.functional.mse_loss(model(x_seq, x_static), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses += loss.item() * len(sel)
        n_seen += len(sel)
    return losses / n_seen


@torch.no_grad()
def predict(model, X, static, day_end, c_idx_const, n_users):
    model.eval()
    out = np.zeros(n_users, dtype=np.float32)
    offsets = np.arange(-SEQ_LEN + 1, 1, dtype=np.int32)
    pos = day_end[c_idx_const] + offsets + SEQ_LEN
    for start in range(0, n_users, BATCH):
        u_idx = np.arange(start, min(start + BATCH, n_users), dtype=np.int32)
        x_seq = torch.from_numpy(X[u_idx[:, None], pos[None, :]].astype(np.float32)).to(DEVICE)
        x_static = torch.from_numpy(static[c_idx_const, u_idx]).to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            out[u_idx] = model(x_seq, x_static).float().cpu().numpy()
    return out


def rmsle_from_log(y_true_log, y_pred_log):
    return float(np.sqrt(np.mean((y_true_log - np.clip(y_pred_log, 0, None)) ** 2)))


def make_pairs(cut_idx, n_users):
    cc = np.repeat(cut_idx, n_users).astype(np.int32)
    uu = np.tile(np.arange(n_users, dtype=np.int32), len(cut_idx))
    return np.stack([cc, uu], axis=1)


def train_and_average(seed, X, static, target, day_end, pairs, n_users,
                      epochs, eval_jobs, y_val_log=None, tag=""):

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqNet(X.shape[-1], static.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    acc = {name: [] for name in eval_jobs}
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, opt, scaler, X, static, target, day_end, pairs)
        sched.step()
        line = f"  {tag}эпоха {epoch:2d}/{epochs} | train MSE {tr:.4f}"

        if y_val_log is not None and "val" in eval_jobs:
            st, de, ci = eval_jobs["val"]
            vp = predict(model, X, st, de, ci, n_users)
            line += f" | val RMSLE {rmsle_from_log(y_val_log, vp):.4f}"
            if epoch > epochs - EPOCH_AVG:
                acc["val"].append(vp)
        elif epoch > epochs - EPOCH_AVG:
            for name, (st, de, ci) in eval_jobs.items():
                acc[name].append(predict(model, X, st, de, ci, n_users))
        print(line)

    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return {name: np.mean(vals, axis=0) for name, vals in acc.items() if vals}


def main():
    print(f"Устройство: {DEVICE}")
    test_feats = pd.read_parquet("test_features.parquet")
    user_ids = test_feats.index.to_numpy()
    n_users = len(user_ids)

    cutoffs, static, target, static_cols = load_static_and_target(user_ids)
    static_test = test_feats.reindex(user_ids)[static_cols].to_numpy(np.float32)
    train_idx, val_i, post_idx = split_cutoffs(cutoffs)

    static, static_test = signed_log1p(static), signed_log1p(static_test)
    flat = static[train_idx].reshape(-1, static.shape[-1])
    mu, sd = flat.mean(axis=0), flat.std(axis=0)
    keep = sd > 1e-6
    dropped = [c for c, k in zip(static_cols, keep) if not k]
    if dropped:
        print(f"Отброшено константных колонок ({len(dropped)}): {dropped}")
    static, static_test = static[:, :, keep], static_test[:, keep]
    mu, sd = mu[keep], sd[keep] + 1e-6
    static = np.clip((static - mu) / sd, -10, 10).astype(np.float32)
    static_test = np.clip((static_test - mu) / sd, -10, 10).astype(np.float32)

    X = build_dense_tensor(user_ids)
    day_end = np.array([(c - START_DATE).days for c in cutoffs], dtype=np.int32)
    static_all = np.concatenate([static, static_test[None, :, :]], axis=0)
    day_end_all = np.concatenate([day_end, [(FINAL_CUTOFF - START_DATE).days]])

    train_pairs = make_pairs(train_idx, n_users)
    y_val_log = np.log1p(target[val_i])
    print(f"Train-пар: {len(train_pairs)} | Val-пар: {n_users}")

    all_idx = np.array(sorted(set(train_idx.tolist()) | set(post_idx.tolist()) | {val_i}))
    all_pairs = make_pairs(all_idx, n_users)

    val_scores, val_preds, test_preds = [], [], []
    for seed in range(42, 42 + N_SEEDS):
        print(f"\nСид {seed}: честная оценка (эмбарго)")
        res = train_and_average(seed, X, static, target, day_end, train_pairs, n_users,
                                EPOCHS, {"val": (static, day_end, val_i)},
                                y_val_log=y_val_log, tag="")
        score = rmsle_from_log(y_val_log, res["val"])
        print(f"  усреднение последних {EPOCH_AVG} эпох: val RMSLE = {score:.4f}")
        val_scores.append(score)
        val_preds.append(res["val"])

        if not MAKE_SUBMISSION:
            continue

        if FINAL_FIT_ALL:
            print(f"  дообучение на всех {len(all_idx)} срезах")
            res2 = train_and_average(seed, X, static, target, day_end, all_pairs, n_users,
                                     EPOCHS, {"test": (static_all, day_end_all, len(cutoffs))},
                                     tag="  ")
            tp = res2["test"]
        else:
            res2 = train_and_average(seed, X, static, target, day_end, train_pairs, n_users,
                                     EPOCHS, {"test": (static_all, day_end_all, len(cutoffs))},
                                     tag="  ")
            tp = res2["test"]

        assert np.isfinite(tp).all(), "NaN/inf в предсказаниях"
        test_preds.append(tp)

    print(f"\nОтдельные сиды: {[f'{s:.4f}' for s in val_scores]}")
    print(f"Среднее по сидам: {np.mean(val_scores):.4f}")
    ens = rmsle_from_log(y_val_log, np.mean(val_preds, axis=0))
    print(f"АНСАМБЛЬ {N_SEEDS} сид(ов): val RMSLE = {ens:.4f}  <-- качество сабмита")

    if not MAKE_SUBMISSION:
        print("\nMAKE_SUBMISSION=False — сабмит не собирался (режим эксперимента).")
        return

    test_avg = np.mean(test_preds, axis=0)
    pd.DataFrame({"user_id": user_ids, "pred_log": test_avg}).to_parquet(
        f"seq_test_pred_{RUN_TAG}.parquet")

    pred = np.clip(np.expm1(test_avg), 0, None)
    submission = pd.DataFrame({"user_id": user_ids, "predict": pred})
    assert len(submission) == 250_000 and np.isfinite(pred).all()
    submission.to_csv(f"submission_{RUN_TAG}.csv", index=False)
    print(f"\nsubmission_{RUN_TAG}.csv сохранён")
    print(submission["predict"].describe())


if __name__ == "__main__":
    main()