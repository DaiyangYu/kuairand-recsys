"""Day 1 EDA script for KuaiRand-1K.

Inspects table schemas, missing values, feedback positive rates, daily
distributions, feature coverage, and candidate time-based train/val/test splits.
Optionally writes a structured Markdown report to `docs/data_notes.md`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

FEEDBACK_COLS = [
    "is_click",
    "long_view",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "is_profile_enter",
]

LOG_DTYPES = {
    "user_id": "int32",
    "video_id": "int32",
    "date": "int32",
    "hourmin": "int16",
    "time_ms": "int64",
    "is_click": "int8",
    "is_like": "int8",
    "is_follow": "int8",
    "is_comment": "int8",
    "is_forward": "int8",
    "is_hate": "int8",
    "long_view": "int8",
    "play_time_ms": "int32",
    "duration_ms": "int32",
    "profile_stay_time": "int32",
    "comment_stay_time": "int32",
    "is_profile_enter": "int8",
    "is_rand": "int8",
    "tab": "int8",
}


def read_csv_fast(path: Path, **kwargs) -> pd.DataFrame:
    """Read CSV with pyarrow engine when available for speed."""
    try:
        return pd.read_csv(path, engine="pyarrow", **kwargs)
    except Exception:
        return pd.read_csv(path, **kwargs)


def schema_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        na_cnt = int(s.isna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "nunique": int(s.nunique(dropna=True)),
                "missing": na_cnt,
                "missing_pct": f"{na_cnt / n * 100:.2f}%" if n > 0 else "0.00%",
            }
        )
    return pd.DataFrame(rows)


def to_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *body])


def run_eda(
    data_dir: Path,
    train_end: int,
    val_end: int,
    output_md: Path | None,
) -> None:
    print(f"Loading KuaiRand-1K tables from: {data_dir}")

    user_df = read_csv_fast(data_dir / "user_features_1k.csv")
    video_df = read_csv_fast(data_dir / "video_features_basic_1k.csv")
    stat_sample = pd.read_csv(data_dir / "video_features_statistic_1k.csv", nrows=5)

    log_p1 = read_csv_fast(
        data_dir / "log_standard_4_08_to_4_21_1k.csv", dtype=LOG_DTYPES
    )
    log_p2 = read_csv_fast(
        data_dir / "log_standard_4_22_to_5_08_1k.csv", dtype=LOG_DTYPES
    )
    log_std = pd.concat([log_p1, log_p2], ignore_index=True)
    del log_p1, log_p2

    log_rand = read_csv_fast(
        data_dir / "log_random_4_22_to_5_08_1k.csv", dtype=LOG_DTYPES
    )

    # 1. Table overview
    overview_df = pd.DataFrame(
        [
            {
                "表名": "log_standard (合并)",
                "行数": f"{len(log_std):,}",
                "列数": log_std.shape[1],
                "说明": f"标准推荐流日志（{log_std['date'].min()} ~ {log_std['date'].max()}）",
            },
            {
                "表名": "log_random_4_22_to_5_08_1k.csv",
                "行数": f"{len(log_rand):,}",
                "列数": log_rand.shape[1],
                "说明": f"随机曝光日志（{log_rand['date'].min()} ~ {log_rand['date'].max()}）",
            },
            {
                "表名": "user_features_1k.csv",
                "行数": f"{len(user_df):,}",
                "列数": user_df.shape[1],
                "说明": "用户静态特征",
            },
            {
                "表名": "video_features_basic_1k.csv",
                "行数": f"{len(video_df):,}",
                "列数": video_df.shape[1],
                "说明": "视频基础属性特征",
            },
            {
                "表名": "video_features_statistic_1k.csv",
                "行数": "(3.3 GB，未全量加载)",
                "列数": stat_sample.shape[1],
                "说明": "视频全局统计特征（存在未来信息穿越风险，暂不使用）",
            },
        ]
    )

    # 2. Feedback positive rates
    fb_rows = []
    for col in FEEDBACK_COLS:
        std_pos = int(log_std[col].sum())
        rand_pos = int(log_rand[col].sum())
        fb_rows.append(
            {
                "反馈信号": col,
                "标准流正例数": f"{std_pos:,}",
                "标准流正例率": f"{std_pos / len(log_std) * 100:.3f}%",
                "随机流正例率": f"{rand_pos / len(log_rand) * 100:.3f}%",
            }
        )
    fb_df = pd.DataFrame(fb_rows)

    # 3. Click vs LongView / Like cross check (crucial for ESMM vs MMoE discussion)
    click_mask = log_std["is_click"] == 1
    non_click_mask = ~click_mask
    cross_rows = []
    for target in ["long_view", "is_like", "is_follow"]:
        pos_given_click = log_std.loc[click_mask, target].mean() * 100
        pos_given_no_click = log_std.loc[non_click_mask, target].mean() * 100
        total_pos = int(log_std[target].sum())
        pos_without_click = int(log_std.loc[non_click_mask, target].sum())
        cross_rows.append(
            {
                "目标": target,
                "P(目标=1 | click=1)": f"{pos_given_click:.3f}%",
                "P(目标=1 | click=0)": f"{pos_given_no_click:.3f}%",
                "click=0 时的正例占比": f"{pos_without_click / max(total_pos, 1) * 100:.2f}%",
            }
        )
    cross_df = pd.DataFrame(cross_rows)

    # 4. Daily distribution
    daily_df = (
        log_std.groupby("date", sort=True)
        .agg(
            impressions=("user_id", "size"),
            users=("user_id", "nunique"),
            videos=("video_id", "nunique"),
            ctr=("is_click", "mean"),
            long_view_rate=("long_view", "mean"),
            like_rate=("is_like", "mean"),
        )
        .reset_index()
    )
    daily_display = daily_df.copy()
    daily_display["impressions"] = daily_display["impressions"].map(lambda x: f"{x:,}")
    daily_display["videos"] = daily_display["videos"].map(lambda x: f"{x:,}")
    daily_display["ctr"] = daily_display["ctr"].map(lambda x: f"{x * 100:.2f}%")
    daily_display["long_view_rate"] = daily_display["long_view_rate"].map(
        lambda x: f"{x * 100:.2f}%"
    )
    daily_display["like_rate"] = daily_display["like_rate"].map(
        lambda x: f"{x * 100:.2f}%"
    )

    # 5. Tab distribution
    tab_df = (
        log_std.groupby("tab", sort=True)
        .agg(
            impressions=("user_id", "size"),
            ctr=("is_click", "mean"),
            long_view_rate=("long_view", "mean"),
            like_rate=("is_like", "mean"),
        )
        .reset_index()
    )
    tab_df["ratio"] = (tab_df["impressions"] / len(log_std) * 100).map(
        lambda x: f"{x:.2f}%"
    )
    tab_df["impressions"] = tab_df["impressions"].map(lambda x: f"{x:,}")
    tab_df["ctr"] = tab_df["ctr"].map(lambda x: f"{x * 100:.2f}%")
    tab_df["long_view_rate"] = tab_df["long_view_rate"].map(lambda x: f"{x * 100:.2f}%")
    tab_df["like_rate"] = tab_df["like_rate"].map(lambda x: f"{x * 100:.2f}%")

    # 6. Feature coverage
    user_set = set(user_df["user_id"].unique())
    video_set = set(video_df["video_id"].unique())
    log_users = set(log_std["user_id"].unique())
    log_videos = set(log_std["video_id"].unique())
    user_cov = len(log_users & user_set) / len(log_users) * 100
    video_cov = len(log_videos & video_set) / len(log_videos) * 100

    # 7. Candidate time-based split & cold-start check
    train_mask = log_std["date"] <= train_end
    val_mask = (log_std["date"] > train_end) & (log_std["date"] <= val_end)
    test_mask = log_std["date"] > val_end

    train_users = set(log_std.loc[train_mask, "user_id"].unique())
    train_videos = set(log_std.loc[train_mask, "video_id"].unique())

    split_rows = []
    for name, mask in [("Train", train_mask), ("Val", val_mask), ("Test", test_mask)]:
        sub = log_std.loc[mask]
        sub_videos = sub["video_id"]
        sub_users = sub["user_id"]
        unseen_video_imp = (~sub_videos.isin(train_videos)).mean() * 100
        unseen_user_imp = (~sub_users.isin(train_users)).mean() * 100
        split_rows.append(
            {
                "划分": name,
                "日期范围": f"{sub['date'].min()} ~ {sub['date'].max()}",
                "样本数": f"{len(sub):,}",
                "占比": f"{len(sub) / len(log_std) * 100:.2f}%",
                "CTR": f"{sub['is_click'].mean() * 100:.2f}%",
                "长播率": f"{sub['long_view'].mean() * 100:.2f}%",
                "点赞率": f"{sub['is_like'].mean() * 100:.2f}%",
                "未见视频曝光占比": f"{unseen_video_imp:.2f}%",
                "未见用户曝光占比": f"{unseen_user_imp:.2f}%",
            }
        )
    split_df = pd.DataFrame(split_rows)

    # 8. User click count distribution in train (for DIN sequence length)
    clicks_per_user = (
        log_std.loc[train_mask & (log_std["is_click"] == 1)]
        .groupby("user_id")
        .size()
    )
    quantiles = clicks_per_user.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()

    # Build Markdown report
    sections = [
        "# KuaiRand-1K 数据说明（Day 1 EDA）",
        "",
        "## 1. 数据表总览",
        to_md_table(overview_df),
        "",
        f"- 日志用户特征覆盖率：`{user_cov:.2f}%`（{len(log_users & user_set):,} / {len(log_users):,}）",
        f"- 日志视频基础特征覆盖率：`{video_cov:.2f}%`（{len(log_videos & video_set):,} / {len(log_videos):,}）",
        "",
        "## 2. 反馈信号正样本比例",
        to_md_table(fb_df),
        "",
        "### `is_click` 与其他反馈信号的交叉关系",
        to_md_table(cross_df),
        "",
        "## 3. `tab`（场景/页面）分布",
        to_md_table(tab_df),
        "",
        "## 4. 按时间划分方案（Train / Val / Test）",
        f"候选方案：Train `<= {train_end}`，Val `{train_end + 1} ~ {val_end}`，Test `> {val_end}`（仅使用标准推荐流，随机曝光流不混入训练）。",
        "",
        to_md_table(split_df),
        "",
        "### 训练集单用户历史点击数分位数（用于确定 DIN 序列长度）",
        (
            f"- P10: `{quantiles[0.1]:.0f}` | P25: `{quantiles[0.25]:.0f}` | "
            f"P50: `{quantiles[0.5]:.0f}` | P75: `{quantiles[0.75]:.0f}` | "
            f"P90: `{quantiles[0.9]:.0f}`"
        ),
        "",
        "## 5. 按天曝光与反馈分布（31 天）",
        to_md_table(daily_display),
        "",
        "## 6. 各表字段与缺失值明细",
        "",
        "### 6.1 标准日志表（`log_standard`）",
        to_md_table(schema_summary(log_std)),
        "",
        "### 6.2 用户特征表（`user_features_1k.csv`）",
        to_md_table(schema_summary(user_df)),
        "",
        "### 6.3 视频基础特征表（`video_features_basic_1k.csv`）",
        to_md_table(schema_summary(video_df)),
        "",
        "## 7. 特征取舍与防穿越约定",
        "- **禁止作为输入特征的列（事后行为/标签信号）**：`is_click`、`long_view`、`is_like`、`is_follow`、`is_comment`、`is_forward`、`is_hate`、`is_profile_enter`、`play_time_ms`、`profile_stay_time`、`comment_stay_time`。",
        "- **暂不使用的表**：`video_features_statistic_1k.csv`（全局窗口聚合统计，直接 join 存在未来信息穿越风险）。",
        "- **编码与归一化规则**：类别词表、连续特征分桶/标准化参数均仅在 Train 上 fit，Val/Test 未见类别统一映射为 `<UNK>`。",
        "- **历史行为序列**：按 `(user_id, time_ms)` 严格排序，只取当前样本**之前**的点击记录，避免未来行为穿越。",
        "",
    ]
    report = "\n".join(sections)

    print("\n" + "=" * 70)
    print(to_md_table(overview_df))
    print("\n--- 反馈信号正例率 ---")
    print(to_md_table(fb_df))
    print("\n--- is_click 与其他目标交叉 ---")
    print(to_md_table(cross_df))
    print("\n--- 时间划分方案与冷启动检查 ---")
    print(to_md_table(split_df))
    print(
        f"\n特征覆盖率: user={user_cov:.2f}%, video={video_cov:.2f}% | "
        f"训练集单用户点击数中位数={quantiles[0.5]:.0f} (P10={quantiles[0.1]:.0f}, P90={quantiles[0.9]:.0f})"
    )
    print("=" * 70)

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(report, encoding="utf-8")
        print(f"\n完整数据说明已写入: {output_md}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 1 EDA for KuaiRand-1K")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to KuaiRand-1K raw CSV directory",
    )
    parser.add_argument(
        "--train-end",
        type=int,
        default=20220502,
        help="Last date (YYYYMMDD, inclusive) for train split",
    )
    parser.add_argument(
        "--val-end",
        type=int,
        default=20220505,
        help="Last date (YYYYMMDD, inclusive) for validation split",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/data_notes.md"),
        help="Output Markdown path for data notes",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda(
        data_dir=args.data_dir,
        train_end=args.train_end,
        val_end=args.val_end,
        output_md=args.output,
    )
