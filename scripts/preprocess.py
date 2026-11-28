"""Day 2: KuaiRand-1K feature engineering & anti-leakage click history construction.

Outputs under data/processed/:
  - train.parquet / val.parquet / test.parquet
      Encoded categorical + bucketized continuous features, labels, and
      per-sample `hist_end_idx` pointer into `click_history.parquet`.
  - click_history.parquet
      Compact chronologically-sorted click stream (user_id, time_ms, video_id,
      author_id, primary_tag) so any sequence length (20/50/100) can be sliced
      in O(1) without duplicating 100-length arrays per row.
  - meta.json
      Feature lists, vocab sizes, user click-history start offsets, split stats.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

TRAIN_END_DATE = 20220502
VAL_END_DATE = 20220505

PAD_ID = 0
UNK_ID = 1
HIGH_CARD_MIN_FREQ = 5
NUM_QUANTILE_BINS = 20

HIGH_CARD_COLS = ("video_id", "author_id", "music_id")
LABEL_COLS = ["is_click", "long_view", "is_like"]

USER_CAT_COLS = [
    "user_active_degree",
    "is_live_streamer",
    "is_video_author",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
    *[f"onehot_feat{i}" for i in range(18)],
]
USER_NUM_COLS = [
    "follow_user_num",
    "fans_user_num",
    "friend_user_num",
    "register_days",
]

VIDEO_LOW_CARD_COLS = [
    "video_type",
    "upload_type",
    "visible_status",
    "music_type",
    "primary_tag",
    "secondary_tag",
]
VIDEO_NUM_COLS = [
    "server_width",
    "server_height",
    "aspect_ratio",
]


def fit_category_encoder(
    series: pd.Series, min_freq: int = 1
) -> tuple[dict, int]:
    """Fit a mapping {raw_val -> int_id} strictly on training data.

    Reserved IDs:
      0 -> <PAD>
      1 -> <UNK> (unseen or freq < min_freq)
      2.. -> kept categories sorted by descending frequency
    """
    vc = series.value_counts(dropna=False)
    kept = vc[vc >= min_freq].index.tolist()
    mapping = {val: idx + 2 for idx, val in enumerate(kept)}
    vocab_size = len(kept) + 2
    return mapping, vocab_size


def transform_category(
    series: pd.Series, mapping: dict, dtype: np.dtype = np.int32
) -> np.ndarray:
    """Map raw values to integer IDs, unseen -> UNK_ID (1)."""
    mapped = series.map(mapping)
    return mapped.fillna(UNK_ID).astype(dtype).to_numpy()


def fit_quantile_edges(values: np.ndarray, n_bins: int = NUM_QUANTILE_BINS) -> np.ndarray:
    """Compute unique quantile bin edges strictly on non-NaN training values."""
    valid = values[~np.isnan(values)]
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(valid, quantiles))
    return edges


def apply_quantile_bins(values: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, int]:
    """Bucketize values using precomputed edges.

    Reserved IDs:
      0 -> <PAD>
      1 -> <MISSING> (NaN)
      2 .. len(edges)+2 -> bins
    """
    out = np.full(len(values), UNK_ID, dtype=np.int16)
    valid_mask = ~np.isnan(values)
    out[valid_mask] = (np.searchsorted(edges, values[valid_mask], side="right") + 2).astype(
        np.int16
    )
    vocab_size = len(edges) + 3
    return out, vocab_size


def load_standard_logs() -> pd.DataFrame:
    """Load and concatenate the two standard log CSVs with compact dtypes."""
    usecols = [
        "user_id",
        "video_id",
        "date",
        "hourmin",
        "time_ms",
        "duration_ms",
        "tab",
        "is_click",
        "long_view",
        "is_like",
    ]
    dtypes = {
        "user_id": "int32",
        "video_id": "int32",
        "date": "int32",
        "hourmin": "int16",
        "time_ms": "int64",
        "duration_ms": "int32",
        "tab": "int16",
        "is_click": "int8",
        "long_view": "int8",
        "is_like": "int8",
    }
    p1 = RAW_DIR / "log_standard_4_08_to_4_21_1k.csv"
    p2 = RAW_DIR / "log_standard_4_22_to_5_08_1k.csv"
    df1 = pd.read_csv(p1, usecols=usecols, dtype=dtypes)
    df2 = pd.read_csv(p2, usecols=usecols, dtype=dtypes)
    df = pd.concat([df1, df2], ignore_index=True)
    del df1, df2
    gc.collect()
    return df


def prepare_user_table(
    train_user_ids: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load and encode user_features_1k.csv using only users seen in Train."""
    uf = pd.read_csv(RAW_DIR / "user_features_1k.csv")
    uf = uf.drop(columns=["is_lowactive_period"], errors="ignore")

    train_u_set = set(train_user_ids.tolist())
    uf_train = uf[uf["user_id"].isin(train_u_set)]

    vocab_sizes: dict[str, int] = {}
    out = pd.DataFrame({"raw_user_id": uf["user_id"].astype(np.int32)})

    # Encode user_id itself (all train users kept)
    u_map, u_vocab = fit_category_encoder(uf_train["user_id"], min_freq=1)
    out["user_id"] = transform_category(uf["user_id"], u_map, dtype=np.int16)
    vocab_sizes["user_id"] = u_vocab

    for col in USER_CAT_COLS:
        tr_s = uf_train[col].astype("object").fillna("__MISSING__").astype(str)
        all_s = uf[col].astype("object").fillna("__MISSING__").astype(str)
        mapping, v_size = fit_category_encoder(tr_s, min_freq=1)
        out[col] = transform_category(all_s, mapping, dtype=np.int16)
        vocab_sizes[col] = v_size

    for col in USER_NUM_COLS:
        tr_vals = uf_train[col].to_numpy(dtype=np.float64)
        all_vals = uf[col].to_numpy(dtype=np.float64)
        edges = fit_quantile_edges(tr_vals)
        binned, v_size = apply_quantile_bins(all_vals, edges)
        out[f"{col}_bin"] = binned
        vocab_sizes[f"{col}_bin"] = v_size

    return out, vocab_sizes


def prepare_video_table(
    train_video_counts: pd.Series,
) -> tuple[pd.DataFrame, dict[str, int], pd.Series]:
    """Load and encode video_features_basic_1k.csv using Train frequencies only."""
    usecols = [
        "video_id",
        "author_id",
        "video_type",
        "upload_dt",
        "upload_type",
        "visible_status",
        "server_width",
        "server_height",
        "music_id",
        "music_type",
        "tag",
    ]
    vf = pd.read_csv(RAW_DIR / "video_features_basic_1k.csv", usecols=usecols)

    # Split multi-tag string (e.g. "20,43") into primary_tag and secondary_tag
    tag_str = vf["tag"].fillna("__MISSING__").astype(str)
    split_tags = tag_str.str.split(",", n=1, expand=True)
    vf["primary_tag"] = split_tags[0]
    vf["secondary_tag"] = (
        split_tags[1].fillna("__NONE__") if 1 in split_tags.columns else "__NONE__"
    )
    del tag_str, split_tags

    # Aspect ratio (height / width), safe against 0 or NaN
    w = vf["server_width"].to_numpy(dtype=np.float64)
    h = vf["server_height"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((w > 0) & (h > 0), h / w, np.nan)
    vf["aspect_ratio"] = ratio

    # Map each video to its impression count in Train (0 if unseen in Train)
    tr_freq = vf["video_id"].map(train_video_counts).fillna(0).astype(np.int64)
    in_train_mask = tr_freq > 0

    vocab_sizes: dict[str, int] = {}
    out = pd.DataFrame(
        {
            "raw_video_id": vf["video_id"].astype(np.int32),
            "is_new_video": (~in_train_mask).astype(np.int8),
        }
    )

    # High-cardinality IDs: aggregate impression counts strictly from Train
    for col in HIGH_CARD_COLS:
        if col == "video_id":
            col_freq = train_video_counts
        else:
            # Sum train impression counts per author_id / music_id
            col_freq = (
                pd.Series(tr_freq.to_numpy(), index=vf[col])
                .groupby(level=0)
                .sum()
            )
        kept = col_freq[col_freq >= HIGH_CARD_MIN_FREQ].sort_values(ascending=False).index
        mapping = {val: idx + 2 for idx, val in enumerate(kept.tolist())}
        out[col] = transform_category(vf[col], mapping, dtype=np.int32)
        vocab_sizes[col] = len(kept) + 2

    # Low-cardinality video categorical features (fit on videos appearing in Train)
    vf_train = vf.loc[in_train_mask]
    for col in VIDEO_LOW_CARD_COLS:
        tr_s = vf_train[col].astype("object").fillna("__MISSING__").astype(str)
        all_s = vf[col].astype("object").fillna("__MISSING__").astype(str)
        mapping, v_size = fit_category_encoder(tr_s, min_freq=1)
        out[col] = transform_category(all_s, mapping, dtype=np.int16)
        vocab_sizes[col] = v_size

    # Continuous video features -> Train quantile bins
    for col in VIDEO_NUM_COLS:
        tr_vals = vf_train[col].to_numpy(dtype=np.float64)
        all_vals = vf[col].to_numpy(dtype=np.float64)
        edges = fit_quantile_edges(tr_vals)
        binned, v_size = apply_quantile_bins(all_vals, edges)
        out[f"{col}_bin"] = binned
        vocab_sizes[f"{col}_bin"] = v_size

    # Keep upload_dt as int32 ordinal days (days since 1970-01-01) for video_age_days
    upload_dt = pd.to_datetime(vf["upload_dt"], format="%Y-%m-%d", errors="coerce")
    upload_days = (upload_dt - pd.Timestamp("1970-01-01")).dt.days.astype("float64")
    upload_days_series = pd.Series(upload_days.to_numpy(), index=vf["video_id"].to_numpy())

    del vf, vf_train
    gc.collect()
    return out, vocab_sizes, upload_days_series


def build_click_history_and_pointers(
    log: pd.DataFrame,
    vid_to_enc_vid: np.ndarray,
    vid_to_enc_author: np.ndarray,
    vid_to_enc_tag: np.ndarray,
) -> tuple[pd.DataFrame, dict[int, int], np.ndarray]:
    """Build strictly-causal per-user click history and per-sample end pointers.

    `log` MUST already be sorted by (user_id, time_ms).
    For every impression (u, t), `hist_end_idx` is the right boundary in
    `click_history` such that click_history[user_start[u] : hist_end_idx]
    contains ALL clicks of user u with `click_time_ms < t` (strictly earlier,
    so same-timestamp batch impressions never leak into each other).
    """
    click_mask = log["is_click"].to_numpy() == 1
    clicks = log.loc[click_mask, ["user_id", "time_ms", "video_id"]].copy()

    raw_click_vids = clicks["video_id"].to_numpy()
    click_hist = pd.DataFrame(
        {
            "raw_user_id": clicks["user_id"].to_numpy(dtype=np.int32),
            "time_ms": clicks["time_ms"].to_numpy(dtype=np.int64),
            "video_id": vid_to_enc_vid[raw_click_vids],
            "author_id": vid_to_enc_author[raw_click_vids],
            "primary_tag": vid_to_enc_tag[raw_click_vids],
        }
    )
    del clicks
    gc.collect()

    # Locate contiguous slice per user in both `log` and `click_hist`
    log_users = log["user_id"].to_numpy()
    log_times = log["time_ms"].to_numpy()
    click_users = click_hist["raw_user_id"].to_numpy()
    click_times = click_hist["time_ms"].to_numpy()

    unique_click_u, click_starts, click_counts = np.unique(
        click_users, return_index=True, return_counts=True
    )
    user_click_bounds: dict[int, tuple[int, int]] = {
        int(u): (int(s), int(s + c))
        for u, s, c in zip(unique_click_u, click_starts, click_counts)
    }

    unique_log_u, log_starts, log_counts = np.unique(
        log_users, return_index=True, return_counts=True
    )
    hist_end_idx = np.zeros(len(log), dtype=np.int32)
    user_click_start: dict[int, int] = {}

    for u, ls, lc in zip(unique_log_u, log_starts, log_counts):
        u_int = int(u)
        if u_int not in user_click_bounds:
            user_click_start[u_int] = 0
            hist_end_idx[ls : ls + lc] = 0
            continue
        cs, ce = user_click_bounds[u_int]
        user_click_start[u_int] = cs
        # side="left" => strictly earlier clicks only (click_time < sample_time)
        rel_pos = np.searchsorted(click_times[cs:ce], log_times[ls : ls + lc], side="left")
        hist_end_idx[ls : ls + lc] = (cs + rel_pos).astype(np.int32)

    return click_hist, user_click_start, hist_end_idx


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading standard logs...")
    log = load_standard_logs()
    print(f"      Loaded {len(log):,} rows in {time.perf_counter() - t0:.1f}s")

    print("[2/6] Sorting strictly by (user_id, time_ms)...")
    log.sort_values(["user_id", "time_ms"], kind="mergesort", inplace=True)
    log.reset_index(drop=True, inplace=True)

    train_mask = (log["date"] <= TRAIN_END_DATE).to_numpy()
    val_mask = ((log["date"] > TRAIN_END_DATE) & (log["date"] <= VAL_END_DATE)).to_numpy()
    test_mask = (log["date"] > VAL_END_DATE).to_numpy()

    print("[3/6] Fitting encoders & quantile bins strictly on Train...")
    vocab_sizes: dict[str, int] = {}

    # Context categorical features (fit on Train)
    # day_of_week derived from YYYYMMDD integer
    unique_dates = pd.Series(log["date"].unique())
    date_dt = pd.to_datetime(unique_dates.astype(str), format="%Y%m%d")
    date_to_dow = dict(zip(unique_dates.tolist(), date_dt.dt.dayofweek.tolist()))
    date_to_days = dict(
        zip(
            unique_dates.tolist(),
            (date_dt - pd.Timestamp("1970-01-01")).dt.days.tolist(),
        )
    )
    log["day_of_week"] = log["date"].map(date_to_dow).astype(np.int8)

    for col in ("tab", "hourmin", "day_of_week"):
        mapping, v_size = fit_category_encoder(log.loc[train_mask, col], min_freq=1)
        log[col] = transform_category(log[col], mapping, dtype=np.int16)
        vocab_sizes[col] = v_size

    # Log-side continuous feature: duration_ms
    dur_vals = log["duration_ms"].to_numpy(dtype=np.float64)
    dur_edges = fit_quantile_edges(dur_vals[train_mask])
    dur_bins, dur_vocab = apply_quantile_bins(dur_vals, dur_edges)
    log["duration_ms_bin"] = dur_bins
    vocab_sizes["duration_ms_bin"] = dur_vocab
    log.drop(columns=["duration_ms"], inplace=True)

    # User table encoding
    train_users = log.loc[train_mask, "user_id"].unique()
    user_enc, user_vocabs = prepare_user_table(train_users)
    vocab_sizes.update(user_vocabs)

    # Video table encoding
    train_video_counts = log.loc[train_mask, "video_id"].value_counts()
    video_enc, video_vocabs, upload_days_series = prepare_video_table(train_video_counts)
    vocab_sizes.update(video_vocabs)

    # Derived continuous feature: video_age_days = exposure_day - upload_day
    exp_days = log["date"].map(date_to_days).to_numpy(dtype=np.float64)
    max_vid = int(max(video_enc["raw_video_id"].max(), log["video_id"].max()))
    vid_to_upload_day = np.full(max_vid + 1, np.nan, dtype=np.float64)
    vid_to_upload_day[upload_days_series.index.to_numpy(dtype=np.int64)] = (
        upload_days_series.to_numpy(dtype=np.float64)
    )
    raw_vids = log["video_id"].to_numpy()
    age_days = exp_days - vid_to_upload_day[raw_vids]
    # Clip minor timezone negatives to 0, cap extreme outliers at 3650 days
    valid_age = ~np.isnan(age_days)
    age_days[valid_age] = np.clip(age_days[valid_age], 0.0, 3650.0)
    age_edges = fit_quantile_edges(age_days[train_mask])
    age_bins, age_vocab = apply_quantile_bins(age_days, age_edges)
    log["video_age_days_bin"] = age_bins
    vocab_sizes["video_age_days_bin"] = age_vocab
    del exp_days, vid_to_upload_day, age_days, upload_days_series
    gc.collect()

    print("[4/6] Building strictly-causal click history & sample pointers...")
    vid_to_enc_vid = np.full(max_vid + 1, UNK_ID, dtype=np.int32)
    vid_to_enc_author = np.full(max_vid + 1, UNK_ID, dtype=np.int32)
    vid_to_enc_tag = np.full(max_vid + 1, UNK_ID, dtype=np.int16)
    v_idx = video_enc["raw_video_id"].to_numpy(dtype=np.int64)
    vid_to_enc_vid[v_idx] = video_enc["video_id"].to_numpy(dtype=np.int32)
    vid_to_enc_author[v_idx] = video_enc["author_id"].to_numpy(dtype=np.int32)
    vid_to_enc_tag[v_idx] = video_enc["primary_tag"].to_numpy(dtype=np.int16)

    click_hist, user_click_start, hist_end_idx = build_click_history_and_pointers(
        log, vid_to_enc_vid, vid_to_enc_author, vid_to_enc_tag
    )
    log["hist_end_idx"] = hist_end_idx
    del vid_to_enc_vid, vid_to_enc_author, vid_to_enc_tag
    gc.collect()

    # Save click history parquet
    click_hist_path = OUT_DIR / "click_history.parquet"
    click_hist.to_parquet(click_hist_path, index=False, compression="zstd")
    print(f"      Saved {click_hist_path} ({len(click_hist):,} clicks)")
    del click_hist
    gc.collect()

    # Prepare fast lookup tables for merging per split
    user_enc_indexed = user_enc.set_index("raw_user_id")
    video_enc_indexed = video_enc.set_index("raw_video_id")
    del user_enc, video_enc
    gc.collect()

    # Define canonical feature lists
    context_cat_cols = ["tab", "hourmin", "day_of_week"]
    sparse_features = (
        context_cat_cols
        + ["user_id"]
        + USER_CAT_COLS
        + list(HIGH_CARD_COLS)
        + VIDEO_LOW_CARD_COLS
    )
    bucket_features = (
        [f"{c}_bin" for c in USER_NUM_COLS]
        + ["duration_ms_bin", "video_age_days_bin"]
        + [f"{c}_bin" for c in VIDEO_NUM_COLS]
    )
    all_features = sparse_features + bucket_features
    aux_cols = ["raw_user_id", "raw_video_id", "is_new_video", "date", "time_ms", "hist_end_idx"]

    print("[5/6] Writing train / val / test parquet splits...")
    split_stats: dict[str, dict] = {}
    splits = [
        ("train", train_mask),
        ("val", val_mask),
        ("test", test_mask),
    ]
    for name, mask in splits:
        sub = log.loc[mask].copy()
        sub.rename(columns={"user_id": "raw_user_id", "video_id": "raw_video_id"}, inplace=True)

        # Join encoded user & video features via reindex (faster & lower RAM than merge)
        u_feats = user_enc_indexed.reindex(sub["raw_user_id"].to_numpy()).reset_index(drop=True)
        v_feats = video_enc_indexed.reindex(sub["raw_video_id"].to_numpy()).reset_index(drop=True)
        sub.reset_index(drop=True, inplace=True)

        part = pd.concat([sub, u_feats, v_feats], axis=1)
        part = part[aux_cols + all_features + LABEL_COLS]

        # Compute history length stats for diagnostics
        starts = np.array([user_click_start[u] for u in part["raw_user_id"].to_numpy()], dtype=np.int32)
        hlens = part["hist_end_idx"].to_numpy() - starts

        out_path = OUT_DIR / f"{name}.parquet"
        part.to_parquet(out_path, index=False, compression="zstd")
        size_mb = out_path.stat().st_size / (1024 * 1024)

        split_stats[name] = {
            "rows": int(len(part)),
            "file_mb": round(size_mb, 2),
            "ctr": round(float(part["is_click"].mean()), 5),
            "long_view_rate": round(float(part["long_view"].mean()), 5),
            "like_rate": round(float(part["is_like"].mean()), 5),
            "new_video_ratio": round(float(part["is_new_video"].mean()), 5),
            "hist_len_mean": round(float(hlens.mean()), 1),
            "hist_len_zero_ratio": round(float((hlens == 0).mean()), 5),
            "hist_len_ge50_ratio": round(float((hlens >= 50).mean()), 5),
        }
        print(
            f"      {name:5s}: {len(part):>10,} rows | {size_mb:6.1f} MB | "
            f"CTR={split_stats[name]['ctr']:.4f} | "
            f"hist>=50: {split_stats[name]['hist_len_ge50_ratio']:.2%}"
        )
        del sub, u_feats, v_feats, part, starts, hlens
        gc.collect()

    print("[6/6] Saving meta.json...")
    meta = {
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "high_card_min_freq": HIGH_CARD_MIN_FREQ,
        "num_quantile_bins": NUM_QUANTILE_BINS,
        "split_dates": {
            "train_end_date": TRAIN_END_DATE,
            "val_end_date": VAL_END_DATE,
        },
        "aux_cols": aux_cols,
        "label_cols": LABEL_COLS,
        "sparse_features": sparse_features,
        "bucket_features": bucket_features,
        "all_features": all_features,
        "vocab_sizes": vocab_sizes,
        "history_cols": ["video_id", "author_id", "primary_tag"],
        "user_click_start": {str(k): v for k, v in user_click_start.items()},
        "split_stats": split_stats,
    }
    meta_path = OUT_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s! Metadata written to {meta_path}")


if __name__ == "__main__":
    main()
