"""KuaiRand-1K 测试集分桶误差分析脚本。

在不修改模型输入的前提下，对已训练好的精排与多目标模型在完整测试集上执行一次推理，
再按多个严格基于训练集或当前样本先验构造的业务维度进行分桶切片，量化各模型在不同子群上的
AUC、GAUC、LogLoss 与校准度（PCOC = 预测均值 / 真实正样本率）。

默认分析维度：
1. 序列标签命中次数桶（hist_tag_hits）：候选视频 primary_tag 在近 20 条历史点击中的出现次数
2. 视频冷热程度桶（video_train_exposures）：视频在训练集中的历史曝光频次（含冷启动新视频）
3. 用户活跃度桶（user_train_exposures）：用户在训练集中的总曝光频次
4. 用户历史点赞倾向桶（user_train_likes）：用户在训练集中的总点赞次数

运行示例：
    .venv/bin/python scripts/analyze_subgroups.py --save-json outputs/subgroup_analysis.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from kuairand_recsys.data import BatchDataLoader, ClickHistoryStore, KuaiRandDataset, load_meta
from kuairand_recsys.metrics import evaluate_binary_predictions
from kuairand_recsys.models import DeepFM, DeepFMDIN, MultiTaskDeepFMDIN
from kuairand_recsys.trainer import resolve_device


DEFAULT_CKPTS = {
    "deepfm": Path("checkpoints/deepfm_tuned_baseline_seed42.pt"),
    "din_click": Path("checkpoints/din_is_click_d32_lr0.0005_wd1e-05_mlp256-128-64_do0.3_seq20_t_attention_seed42.pt"),
    "din_like": Path("checkpoints/din_is_like_d32_lr0.0005_wd1e-05_mlp256-128-64_do0.3_seq20_t_attention_seed42.pt"),
    "shared_bottom": Path("checkpoints/mtl_shared_bottom_d32_exp256-128_tw64_seq20_t_do0.3_lr0.0005_wd1e-05_seed42.pt"),
    "mmoe": Path("checkpoints/mtl_mmoe_d32_exp256-128_tw64_seq20_t_do0.3_lr0.0005_wd1e-05_E4_w1.0-1.0-5.0_seed42.pt"),
}


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="在 KuaiRand-1K 测试集上执行多模型分桶误差分析。")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-json", type=Path, default=Path("outputs/subgroup_analysis.json"))
    return parser.parse_args()


@torch.no_grad()
def predict_single_task(
    model: torch.nn.Module,
    loader: BatchDataLoader,
    device: torch.device,
    use_seq: bool,
) -> np.ndarray:
    """在测试集上执行单目标模型推理并返回概率向量。"""
    model.eval()
    preds: list[np.ndarray] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        if use_seq:
            logits = model(
                x,
                hist_video_id=batch["hist_video_id"].to(device, non_blocking=True),
                hist_author_id=batch["hist_author_id"].to(device, non_blocking=True),
                hist_primary_tag=batch["hist_primary_tag"].to(device, non_blocking=True),
                hist_mask=batch["hist_mask"].to(device, non_blocking=True),
            )
        else:
            logits = model(x)
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float64)


@torch.no_grad()
def predict_multitask(
    model: MultiTaskDeepFMDIN,
    loader: BatchDataLoader,
    task_names: tuple[str, ...],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """在测试集上执行多目标模型推理并返回各任务概率字典。"""
    model.eval()
    bufs: dict[str, list[np.ndarray]] = {t: [] for t in task_names}
    for batch in loader:
        logits = model(
            batch["x"].to(device, non_blocking=True),
            hist_video_id=batch["hist_video_id"].to(device, non_blocking=True),
            hist_author_id=batch["hist_author_id"].to(device, non_blocking=True),
            hist_primary_tag=batch["hist_primary_tag"].to(device, non_blocking=True),
            hist_mask=batch["hist_mask"].to(device, non_blocking=True),
        )
        probs = torch.sigmoid(logits).cpu().numpy()
        for idx, name in enumerate(task_names):
            bufs[name].append(probs[:, idx])
    return {name: np.concatenate(bufs[name], axis=0).astype(np.float64) for name in task_names}


def compute_hist_tag_hits(loader: BatchDataLoader, tag_col_idx: int) -> np.ndarray:
    """统计每条测试样本候选视频的 primary_tag 在近 L 条有效历史点击中的命中次数。"""
    hits_list: list[np.ndarray] = []
    for batch in loader:
        target_tag = batch["x"][:, tag_col_idx].numpy()[:, None]
        hist_tag = batch["hist_primary_tag"].numpy()
        hist_mask = batch["hist_mask"].numpy().astype(bool)
        hits = ((hist_tag == target_tag) & hist_mask).sum(axis=1)
        hits_list.append(hits.astype(np.int32))
    return np.concatenate(hits_list, axis=0)


def compute_bucket_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    user_ids: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int | None]:
    """计算单个子群桶内的样本数、正样本率、校准度（PCOC）、AUC、GAUC 与 LogLoss。"""
    n = int(mask.sum())
    if n == 0:
        return {"count": 0, "pos_rate": None, "mean_pred": None, "pcoc": None, "auc": None, "gauc": None, "logloss": None}

    yt = y_true[mask]
    yp = y_pred[mask]
    uids = user_ids[mask]
    pos_rate = float(yt.mean())
    mean_pred = float(yp.mean())
    pcoc = float(mean_pred / pos_rate) if pos_rate > 0 else None

    if yt.min() == yt.max():
        return {
            "count": n,
            "pos_rate": pos_rate,
            "mean_pred": mean_pred,
            "pcoc": pcoc,
            "auc": None,
            "gauc": None,
            "logloss": None,
        }

    m = evaluate_binary_predictions(
        y_true=yt,
        y_prob=yp,
        user_ids=uids,
        check_sklearn=False,
    )
    return {
        "count": n,
        "pos_rate": pos_rate,
        "mean_pred": mean_pred,
        "pcoc": pcoc,
        "auc": float(m["auc"]),
        "gauc": float(m["gauc"]) if "gauc" in m else None,
        "logloss": float(m["logloss"]),
    }


def make_buckets(values: np.ndarray, specs: list[tuple[str, int, int]]) -> list[tuple[str, np.ndarray]]:
    """按闭区间 [lo, hi] 列表生成分桶名称与布尔掩码。"""
    return [(label, (values >= lo) & (values <= hi)) for label, lo, hi in specs]


def print_comparison_table(
    title: str,
    buckets: list[tuple[str, np.ndarray]],
    total_n: int,
    y_true: np.ndarray,
    user_ids: np.ndarray,
    model_preds: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    """打印并汇总某一分桶维度下多模型的对比指标表。"""
    print(f"\n================ {title} ================")
    header_models = " | ".join(f"{name} (AUC / GAUC / PCOC)" for name, _ in model_preds)
    delta_label = ""
    if len(model_preds) >= 2:
        delta_label = f" | Δ({model_preds[-1][0]}-{model_preds[0][0]}) AUC / GAUC"
    print(f"{'Bucket':<18s} | {'N (Share)':<16s} | {'PosRate':<7s} | {header_models}{delta_label}")
    print("-" * 125)

    out: dict[str, Any] = {}
    for label, mask in buckets:
        n = int(mask.sum())
        share = n / total_n
        pos_rate = float(y_true[mask].mean()) if n > 0 else 0.0
        bucket_res: dict[str, Any] = {"count": n, "share": share, "pos_rate": pos_rate, "models": {}}
        cells = []
        for mname, pred in model_preds:
            bm = compute_bucket_metrics(y_true, pred, user_ids, mask)
            bucket_res["models"][mname] = bm
            auc_s = f"{bm['auc']:.5f}" if bm["auc"] is not None else "   N/A "
            gauc_s = f"{bm['gauc']:.5f}" if bm["gauc"] is not None else "   N/A "
            pcoc_s = f"{bm['pcoc']:.3f}" if bm["pcoc"] is not None else " N/A "
            cells.append(f"{auc_s} / {gauc_s} / {pcoc_s}")
        delta_str = ""
        if len(model_preds) >= 2:
            m0 = bucket_res["models"][model_preds[0][0]]
            m1 = bucket_res["models"][model_preds[-1][0]]
            if m0["auc"] is not None and m1["auc"] is not None:
                da = m1["auc"] - m0["auc"]
                dg = (m1["gauc"] - m0["gauc"]) if (m0["gauc"] is not None and m1["gauc"] is not None) else 0.0
                delta_str = f" | {da:+.5f} / {dg:+.5f}"
        print(f"{label:<18s} | {n:>8,d} ({share:5.1%}) | {pos_rate:7.4f} | " + " | ".join(cells) + delta_str)
        out[label] = bucket_res
    return out


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = resolve_device(args.device)

    for key, path in DEFAULT_CKPTS.items():
        if not path.exists():
            raise FileNotFoundError(f"缺少模型权重文件 ({key}): {path}")

    meta = load_meta(args.data_dir)
    history_store = ClickHistoryStore(args.data_dir, meta)
    task_names = ("is_click", "long_view", "is_like")
    seq_fields = ("primary_tag",)

    test_ds = KuaiRandDataset(
        split="test",
        data_dir=args.data_dir,
        target_cols=list(task_names),
        seq_len=args.seq_len,
        history_store=history_store,
    )
    test_loader = BatchDataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    field_dims = test_ds.field_dims
    tag_col_idx = test_ds.feature_cols.index("primary_tag")
    target_field_indices = (tag_col_idx,)
    total_n = len(test_ds)
    print(f"Loaded Test split: {total_n:,} rows | device={device}")

    # 1. 严格基于训练集统计视频曝光频次、用户活跃度与用户历史点赞数（零穿越）
    tr_df = pq.read_table(
        args.data_dir / "train.parquet",
        columns=["raw_user_id", "raw_video_id", "is_like"],
    ).to_pandas()
    te_df = pq.read_table(
        args.data_dir / "test.parquet",
        columns=["raw_user_id", "raw_video_id", "is_click", "long_view", "is_like"],
    ).to_pandas()

    v_tr_cnt = tr_df["raw_video_id"].value_counts()
    u_tr_exp = tr_df["raw_user_id"].value_counts()
    u_tr_like = tr_df.groupby("raw_user_id")["is_like"].sum()

    te_v_cnt = te_df["raw_video_id"].map(v_tr_cnt).fillna(0).to_numpy(dtype=np.int64)
    te_u_exp = te_df["raw_user_id"].map(u_tr_exp).fillna(0).to_numpy(dtype=np.int64)
    te_u_like = te_df["raw_user_id"].map(u_tr_like).fillna(0).to_numpy(dtype=np.int64)
    user_ids = te_df["raw_user_id"].to_numpy(dtype=np.int64)
    y_click = te_df["is_click"].to_numpy(dtype=np.float64)
    y_long = te_df["long_view"].to_numpy(dtype=np.float64)
    y_like = te_df["is_like"].to_numpy(dtype=np.float64)
    del tr_df, te_df
    gc.collect()

    print("Computing hist_tag_hits on Test split...")
    hist_tag_hits = compute_hist_tag_hits(test_loader, tag_col_idx)

    # 2. 依次加载各模型执行一次测试集前向推理
    preds: dict[str, Any] = {}

    print("Predicting DeepFM (E03b, is_click)...")
    deepfm = DeepFM(field_dims=field_dims, embed_dim=32, mlp_dims=(256, 128, 64), dropout=0.3).to(device)
    deepfm.load_state_dict(torch.load(DEFAULT_CKPTS["deepfm"], map_location=device, weights_only=True))
    preds["deepfm_click"] = predict_single_task(deepfm, test_loader, device, use_seq=False)
    del deepfm

    print("Predicting DIN (E04d, is_click)...")
    din_click = DeepFMDIN(
        field_dims=field_dims,
        target_field_indices=target_field_indices,
        embed_dim=32,
        mlp_dims=(256, 128, 64),
        att_dims=(80, 40),
        dropout=0.3,
        seq_pooling="attention",
        use_softmax=False,
        seq_fields=seq_fields,
    ).to(device)
    din_click.load_state_dict(torch.load(DEFAULT_CKPTS["din_click"], map_location=device, weights_only=True))
    preds["din_click"] = predict_single_task(din_click, test_loader, device, use_seq=True)
    del din_click

    print("Predicting Single-Task DIN (M01, is_like)...")
    din_like = DeepFMDIN(
        field_dims=field_dims,
        target_field_indices=target_field_indices,
        embed_dim=32,
        mlp_dims=(256, 128, 64),
        att_dims=(80, 40),
        dropout=0.3,
        seq_pooling="attention",
        use_softmax=False,
        seq_fields=seq_fields,
    ).to(device)
    din_like.load_state_dict(torch.load(DEFAULT_CKPTS["din_like"], map_location=device, weights_only=True))
    preds["single_like"] = predict_single_task(din_like, test_loader, device, use_seq=True)
    del din_like

    print("Predicting Shared-Bottom (M02, 3-task)...")
    sb = MultiTaskDeepFMDIN(
        field_dims=field_dims,
        target_field_indices=target_field_indices,
        num_tasks=3,
        arch="shared_bottom",
        embed_dim=32,
        expert_dims=(256, 128),
        tower_dims=(64,),
        att_dims=(80, 40),
        dropout=0.3,
        seq_pooling="attention",
        use_softmax=False,
        seq_fields=seq_fields,
    ).to(device)
    sb.load_state_dict(torch.load(DEFAULT_CKPTS["shared_bottom"], map_location=device, weights_only=True))
    preds["sb"] = predict_multitask(sb, test_loader, task_names, device)
    del sb

    print("Predicting MMoE (M04 E=4 w=1:1:5, 3-task)...")
    mmoe = MultiTaskDeepFMDIN(
        field_dims=field_dims,
        target_field_indices=target_field_indices,
        num_tasks=3,
        arch="mmoe",
        embed_dim=32,
        expert_dims=(256, 128),
        tower_dims=(64,),
        num_experts=4,
        att_dims=(80, 40),
        dropout=0.3,
        seq_pooling="attention",
        use_softmax=False,
        seq_fields=seq_fields,
    ).to(device)
    mmoe.load_state_dict(torch.load(DEFAULT_CKPTS["mmoe"], map_location=device, weights_only=True))
    preds["mmoe"] = predict_multitask(mmoe, test_loader, task_names, device)
    del mmoe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. 构造分桶并汇总对比指标
    tag_hit_buckets = make_buckets(
        hist_tag_hits,
        [("0 hits (explore)", 0, 0), ("1-2 hits", 1, 2), ("3-5 hits", 3, 5), (">=6 hits (strong)", 6, 20)],
    )
    video_pop_buckets = make_buckets(
        te_v_cnt,
        [("0 (new video)", 0, 0), ("1-4 (tail/<UNK>)", 1, 4), ("5-50 (mid)", 5, 50), (">50 (head)", 51, 10**9)],
    )
    user_act_buckets = make_buckets(
        te_u_exp,
        [("Low (<=7k)", 0, 7000), ("Mid (7k-22k)", 7001, 22000), ("High (>22k)", 22001, 10**9)],
    )
    user_like_buckets = make_buckets(
        te_u_like,
        [("0 likes", 0, 0), ("1-20 likes", 1, 20), ("21-150 likes", 21, 150), (">150 likes", 151, 10**9)],
    )

    results: dict[str, Any] = {}
    results["dim1_hist_tag_hits_click"] = print_comparison_table(
        "Dim 1: 近 20 条历史标签命中次数 (is_click: DeepFM vs DIN)",
        tag_hit_buckets,
        total_n,
        y_click,
        user_ids,
        [("DeepFM", preds["deepfm_click"]), ("DIN", preds["din_click"])],
    )
    results["dim2_video_pop_click"] = print_comparison_table(
        "Dim 2a: 视频训练集曝光热度 (is_click: DeepFM vs DIN vs MMoE)",
        video_pop_buckets,
        total_n,
        y_click,
        user_ids,
        [("DeepFM", preds["deepfm_click"]), ("DIN", preds["din_click"]), ("MMoE", preds["mmoe"]["is_click"])],
    )
    results["dim2_video_pop_like"] = print_comparison_table(
        "Dim 2b: 视频训练集曝光热度 (is_like: SharedBottom vs MMoE vs SingleLike)",
        video_pop_buckets,
        total_n,
        y_like,
        user_ids,
        [("SharedBottom", preds["sb"]["is_like"]), ("MMoE", preds["mmoe"]["is_like"]), ("SingleLike", preds["single_like"])],
    )
    results["dim3_user_act_click"] = print_comparison_table(
        "Dim 3a: 用户训练集曝光活跃度 (is_click: DeepFM vs DIN vs MMoE)",
        user_act_buckets,
        total_n,
        y_click,
        user_ids,
        [("DeepFM", preds["deepfm_click"]), ("DIN", preds["din_click"]), ("MMoE", preds["mmoe"]["is_click"])],
    )
    results["dim3_user_like_propensity"] = print_comparison_table(
        "Dim 3b: 用户训练集点赞频次 (is_like: SharedBottom vs MMoE vs SingleLike)",
        user_like_buckets,
        total_n,
        y_like,
        user_ids,
        [("SharedBottom", preds["sb"]["is_like"]), ("MMoE", preds["mmoe"]["is_like"]), ("SingleLike", preds["single_like"])],
    )
    results["dim3_user_act_long_view"] = print_comparison_table(
        "Dim 3c: 用户训练集曝光活跃度 (long_view: SharedBottom vs MMoE)",
        user_act_buckets,
        total_n,
        y_long,
        user_ids,
        [("SharedBottom", preds["sb"]["long_view"]), ("MMoE", preds["mmoe"]["long_view"])],
    )

    wall_s = time.perf_counter() - t0
    results["wall_time_s"] = wall_s
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved subgroup analysis JSON to {args.save_json} (wall time: {wall_s:.1f}s)")


if __name__ == "__main__":
    main()
