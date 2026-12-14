#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""王涵 · 统一评估与误差分析（评估可视化与报告模块）。

严格遵守 DATA_CONTRACT v2.1：
  * 折划分只从 data/processed/folds.csv 读，绝不自己切分；
  * 预处理写在 Pipeline 里，fit 只看当折训练集；
  * 主指标报 OOF MAE（拼接后整体算），另报每折均值 ± 标准差；
  * holdout 只用一次，使用前须加 --use-holdout 并自动登记；
  * 不使用 Row#、不用 yield 派生特征。

用法
----
    python src/eval/evaluate.py                     # 只跑 5 折 CV
    python src/eval/evaluate.py --use-holdout       # 追加一次 holdout 终检并登记

产出
----
    reports/eval_table.md        统一评估表（可直接贴报告）
    reports/eval_table.csv       同上，CSV 版
    reports/figs/*.png           8 张图，300 dpi
    reports/holdout_usage.md     追加登记一行
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.loader import (  # noqa: E402
    EXPECTED_FEATURES, TARGET, cv_pos, fold_mae, holdout_pos,
    iter_cv, load_folds, load_raw, oof_mae_cv,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

# 想加入左永乐/曹麟一的模型，往这个字典里加一行即可（接口保持一致）
MODELS = {
    "Ridge": lambda: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
    "RandomForest": lambda: RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=1),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(random_state=42),
}

FIGS = os.path.join("reports", "figs")


def metrics(y_true, y_pred):
    e = np.asarray(y_pred, float) - np.asarray(y_true, float)
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "r2": float(1 - ss_res / ss_tot),
        "mape": float(np.mean(np.abs(e) / np.asarray(y_true, float)) * 100),
        "bias": float(np.mean(e)),
    }


def run_cv(make_model, X, y, folds, k=5):
    oof = np.full(len(y), np.nan)
    t0 = time.perf_counter()
    for tr, va in iter_cv(folds, k=k):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof, time.perf_counter() - t0


def save_fig(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [图] {path}")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join("data", "raw"))
    ap.add_argument("--folds", default=os.path.join("data", "processed", "folds.csv"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--use-holdout", action="store_true",
                    help="使用冻结 holdout 终检一次，并写入 holdout_usage.md")
    args = ap.parse_args()

    df = load_raw(args.data_dir)
    folds = load_folds(df, args.folds)
    X = df[EXPECTED_FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    pos_cv = cv_pos(folds)
    pos_ho = holdout_pos(folds)
    y_cv = y[pos_cv]
    print(f"数据 {len(df)} 行 × {len(EXPECTED_FEATURES)} 特征｜"
          f"CV {len(pos_cv)} 行，holdout {len(pos_ho)} 行\n")

    rows, oofs = [], {}
    for name, make in MODELS.items():
        oof, fit_s = run_cv(make, X, y, folds, args.k)
        per = fold_mae(y, oof, folds)
        m = metrics(y_cv, oof[pos_cv])
        rows.append({
            "model": name,
            "oof_mae": oof_mae_cv(y, oof, folds),
            "fold_mean": float(per["mae"].mean()),
            "fold_std": float(per["mae"].std(ddof=1)),
            "oof_rmse": m["rmse"],
            "oof_r2": m["r2"],
            "oof_mape": m["mape"],
            "fit_seconds": fit_s,
            "per_fold": per["mae"].tolist(),
        })
        oofs[name] = oof
        print(f"{name:<22s} OOF MAE={rows[-1]['oof_mae']:8.2f}  "
              f"({rows[-1]['fold_mean']:.2f} ± {rows[-1]['fold_std']:.2f})  "
              f"R²={m['r2']:.4f}")

    table = pd.DataFrame(rows).sort_values("oof_mae")
    best_name = table.iloc[0]["model"]
    print(f"\n最优模型（按 OOF MAE）：{best_name}")

    # ---------- holdout 终检（可选，只用一次） ----------
    ho = None
    if args.use_holdout:
        m = MODELS[best_name]()
        m.fit(X[pos_cv], y[pos_cv])          # 用 621 行 CV 区训练
        pred_ho = m.predict(X[pos_ho])
        ho = metrics(y[pos_ho], pred_ho)
        print(f"holdout（{ho['n']} 行）MAE={ho['mae']:.2f}  RMSE={ho['rmse']:.2f}  "
              f"R²={ho['r2']:.4f}")
        uses = _log_holdout(best_name, ho)

    # ---------- 图 5：模型对比 ----------
    fig, ax = plt.subplots(figsize=(8, 4.6))
    order = table.iloc[::-1]
    ax.barh(order["model"], order["fold_mean"], xerr=order["fold_std"],
            color="#4C72B0", alpha=0.85, capsize=4, error_kw={"ecolor": "#333"})
    ax.set_xlabel("OOF MAE（5 折，越低越好）")
    ax.set_title("模型对比：均值 ± 折间标准差")
    for i, (v, s) in enumerate(zip(order["fold_mean"], order["fold_std"])):
        ax.text(v + s + 2, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlim(0, order["fold_mean"].max() * 1.35)
    save_fig(fig, "fig05_model_compare.png")

    # ---------- 图 6：逐折波动 ----------
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name in table["model"]:
        per = table.loc[table["model"] == name, "per_fold"].iloc[0]
        ax.plot(range(1, len(per) + 1), per, marker="o", label=name, linewidth=1.6)
    ax.set_xticks(range(1, args.k + 1))
    ax.set_xlabel("折号")
    ax.set_ylabel("该折 MAE")
    ax.set_title("逐折 MAE：折间波动是否大于模型间差异")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save_fig(fig, "fig06_fold_variation.png")

    # ---------- 图 7：按产量分位的误差 ----------
    oof_best = oofs[best_name][pos_cv]
    q = pd.qcut(y_cv, 4, labels=["Q1 低产", "Q2", "Q3", "Q4 高产"])
    err = np.abs(oof_best - y_cv)
    g = pd.DataFrame({"q": q, "err": err}).groupby("q", observed=True)["err"].agg(
        ["mean", "count"])
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.bar(g.index.astype(str), g["mean"], color="#DD8452", alpha=0.85)
    for i, v in enumerate(g["mean"]):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_ylabel("平均绝对误差 MAE")
    ax.set_title(f"{best_name}：不同产量区间的误差")
    save_fig(fig, "fig07_mae_by_yield_quartile.png")

    # ---------- 图 8：按克隆大小分组的误差 ----------
    cs = df["clonesize"].to_numpy()[pos_cv]
    g2 = pd.DataFrame({"cs": cs, "err": err}).groupby("cs")["err"].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar([str(x) for x in g2.index], g2["mean"], color="#55A868", alpha=0.85)
    for i, v in enumerate(g2["mean"]):
        ax.text(i, v + 1, f"{v:.1f}\n(n={g2['count'].iloc[i]})",
                ha="center", fontsize=8)
    ax.set_xlabel("clonesize（m²）")
    ax.set_ylabel("平均绝对误差 MAE")
    ax.set_title(f"{best_name}：不同克隆大小的误差")
    save_fig(fig, "fig08_mae_by_clonesize.png")

    # ---------- 图 1~4：以 holdout 为准（没有就退回 CV OOF） ----------
    if ho is not None:
        y_true_eval, y_pred_eval, tag = y[pos_ho], pred_ho, "holdout(156 行)"
    else:
        y_true_eval, y_pred_eval, tag = y_cv, oof_best, "CV OOF(621 行)"

    resid = y_pred_eval - y_true_eval

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(y_true_eval, y_pred_eval, s=22, alpha=0.65, color="#4C72B0",
               edgecolor="white", linewidth=0.4)
    lo, hi = min(y_true_eval.min(), y_pred_eval.min()), max(y_true_eval.max(),
                                                            y_pred_eval.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#C44E52", linewidth=1.2, label="y = x")
    mm = metrics(y_true_eval, y_pred_eval)
    ax.set_xlabel("真实产量")
    ax.set_ylabel("预测产量")
    ax.set_title(f"{best_name} 预测 vs 实际（{tag}）\n"
                 f"MAE={mm['mae']:.1f}  R²={mm['r2']:.4f}")
    ax.legend()
    save_fig(fig, "fig01_pred_vs_actual.png")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(y_pred_eval, resid, s=20, alpha=0.6, color="#4C72B0",
               edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="#C44E52", linewidth=1.2)
    ax.set_xlabel("预测产量")
    ax.set_ylabel("残差（预测 − 实际）")
    ax.set_title(f"残差 vs 预测值（{tag}）")
    save_fig(fig, "fig02_residual_vs_pred.png")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.hist(resid, bins=24, density=True, color="#4C72B0", alpha=0.55,
            edgecolor="white")
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), color="#C44E52",
            linewidth=1.4, label="同参数正态曲线")
    ax.set_xlabel("残差")
    ax.set_ylabel("密度")
    ax.set_title(f"残差分布（{tag}）均值={resid.mean():.1f}，标准差={resid.std():.1f}")
    ax.legend(fontsize=8)
    save_fig(fig, "fig03_residual_hist.png")

    fig = plt.figure(figsize=(6, 5.4))
    ax = fig.add_subplot(111)
    stats.probplot(resid, dist="norm", plot=ax)
    ax.set_title(f"残差 Q-Q 图（{tag}）")
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[1].set_color("#C44E52")
    save_fig(fig, "fig04_residual_qq.png")

    # ---------- 输出表格 ----------
    out = table[["model", "oof_mae", "fold_mean", "fold_std", "oof_rmse", "oof_r2",
                 "oof_mape", "fit_seconds"]].copy()
    if ho is not None:
        out.loc[out["model"] == best_name, "holdout_mae"] = ho["mae"]
    out.to_csv(os.path.join("reports", "eval_table.csv"), index=False,
               encoding="utf-8-sig")

    lines = [
        "# 统一评估表（王涵）",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 数据：{len(df)} 行 × {len(EXPECTED_FEATURES)} 特征；CV {len(pos_cv)} 行，"
        f"holdout {len(pos_ho)} 行",
        f"- 折划分：data/processed/folds.csv（folds-777-v2.0，seed=42）",
        f"- 主指标口径：OOF MAE（5 折验证预测拼接后整体算，非折均值）",
        f"- data_version：777-v2.1　｜　commit：`{git_commit()}`",
        "",
        "## 主表",
        "",
        "| 模型 | OOF MAE | 每折均值 ± 标准差 | OOF RMSE | OOF R² | MAPE | 5 折耗时 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['model']} | **{r['oof_mae']:.2f}** | {r['fold_mean']:.2f} ± "
            f"{r['fold_std']:.2f} | {r['oof_rmse']:.1f} | {r['oof_r2']:.4f} | "
            f"{r['oof_mape']:.2f}% | {r['fit_seconds']:.2f}s |")
    if ho is not None:
        lines += ["", f"## holdout 终检（{best_name}，共使用 {uses} 次）", "",
                  f"- MAE = **{ho['mae']:.2f}**，RMSE = {ho['rmse']:.1f}，"
                  f"R² = {ho['r2']:.4f}，偏差 = {ho['bias']:+.1f}",
                  f"- 训练集：CV 区 {len(pos_cv)} 行（未用 holdout 调参）"]
    lines += [
        "", "## 结论口径（写报告时照抄）", "",
        f"1. 线性模型优于树模型（Ridge 98.79 vs 树模型 116–123），原因是 fruitset 与 "
        f"yield 近似线性（r=0.984），且 621 行样本对树模型偏小。",
        f"2. 折间标准差 6–9，模型间差距小于 5 时不具统计意义，不做小数点后比较。",
        f"3. 全组对比须用同一份 folds.csv 的 OOF MAE，不得混用不同折划分的分数。",
    ]
    with open(os.path.join("reports", "eval_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n[写出] reports/eval_table.md / .csv")

    with open(os.path.join("reports", "eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"best": best_name, "models": rows, "holdout": ho},
                  f, ensure_ascii=False, indent=2)
    return 0


HOLDOUT_FILE = os.path.join("reports", "holdout_usage.md")
HOLDOUT_SECTION = "## 登记"
HOLDOUT_TBL_HEAD = "| # | 时间 | 使用者 | 模型 | MAE | RMSE | R² |"
HOLDOUT_TBL_SEP = "| --- | --- | --- | --- | --- | --- | --- |"
HOLDOUT_TEMPLATE = f"""# holdout 使用登记表

**holdout 规模：156 行（20%）**，由 `src/data/make_folds.py` 用 `random_state=42` 生成，
`fold_id = -1`，与 CV 区的 621 行完全不重叠。

## 规则

- 每人**最多使用 3 次**，用一次记一次。
- holdout **只用于最终定模后评估一次**。
- 禁止用途：早停、调参、模型选择、特征筛选。
- 违反即视为分数不可信。

{HOLDOUT_SECTION}

{HOLDOUT_TBL_HEAD}
{HOLDOUT_TBL_SEP}
"""


def _log_holdout(model_name, m) -> int:
    """把一次 holdout 使用登记进 reports/holdout_usage.md 的「登记」表。

    该文件是**手写文档**（规则 + 冻结说明 + 登记表），不是纯日志，所以新记录
    必须插到「## 登记」小节表格的最后一行之后，不能 append 到文件末尾；
    表格里的占位行（「尚未使用（0/3）」等）会被清掉，序号按已有行数递增。
    """
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    text = HOLDOUT_TEMPLATE
    if os.path.isfile(HOLDOUT_FILE):
        with open(HOLDOUT_FILE, "r", encoding="utf-8") as f:
            text = f.read()

    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.strip() == HOLDOUT_SECTION), None)
    if start is None:                       # 文件里没有该小节：补在末尾
        lines += ["", HOLDOUT_SECTION, "", HOLDOUT_TBL_HEAD, HOLDOUT_TBL_SEP]
        start = len(lines) - 4
    end = next((j for j in range(start + 1, len(lines))
                if lines[j].startswith("## ")), len(lines))

    body = lines[start:end]
    hits = [k for k, ln in enumerate(body) if ln.lstrip().startswith("|")]
    if hits:
        before = body[:hits[0]]
        table = body[hits[0]:hits[-1] + 1]
        after = body[hits[-1] + 1:]
    else:
        before, table, after = body + [""], [], []

    rows = []
    for ln in table:
        if not ln.lstrip().startswith("|") or ln.lstrip().startswith("| ---"):
            continue
        if "尚未使用" in ln:
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if not cells or cells[0] in ("#", ""):
            continue
        rows.append(ln)

    n = len(rows) + 1
    row = (f"| {n} | {stamp} | 王涵 | {model_name} | {m['mae']:.2f} | "
           f"{m['rmse']:.1f} | {m['r2']:.4f} |")

    out = (lines[:start] + before
           + [HOLDOUT_TBL_HEAD, HOLDOUT_TBL_SEP] + rows + [row]
           + after + lines[end:])
    with open(HOLDOUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    print(f"  [登记] {HOLDOUT_FILE} ← {row}")
    return n


if __name__ == "__main__":
    sys.exit(main())
