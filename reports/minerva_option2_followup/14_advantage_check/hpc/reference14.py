"""Stage 14. Reference repeatability, with the independent scene as sampling unit."""
import csv
import math
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np


METRICS = ("cost90", "success", "g990")
LEFT, RIGHT = np.triu_indices(6, 1)
IDENTITY = ("task", "group", "k", "backend", "event", "frame")
BOOT = 5000


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _mean(panel, metric, repeats):
    # Round before comparing, so sums of identical rewards don't turn into wins.
    data = np.asarray(panel[metric], dtype=np.float64)
    if data.shape != (repeats, 6) or not np.isfinite(data).all():
        raise ValueError(f"Invalid {metric} matrix for {repeats} repeats")
    return np.round(data.mean(0), 12)


def _top(x):
    win = x == x.max()
    return win / win.sum()


def _compare(a, b, pa=None, pb=None, symmetric=False):
    """Compare two candidate orderings. Selection benefits use disjoint suffixes."""
    u = np.sign(a[LEFT] - a[RIGHT])
    v = np.sign(b[LEFT] - b[RIGHT])
    n = int(np.count_nonzero(u * v))
    agree = int(np.sum(u * v > 0))
    w, z = _top(a), _top(b)
    row = dict(
        comparable=n, agree=agree, disagree=n-agree,
        tie_a=int(np.sum(u == 0)), tie_b=int(np.sum(v == 0)),
        tie_both=int(np.sum((u == 0) & (v == 0))),
        coverage=n/15, agreement=agree/n if n else None,
        top1=float(w @ z) if np.ptp(a) and np.ptp(b) else None,
        gain_ab=None, gain_ba=None, gain=None, success_gain=None)
    if pa is not None:
        def benefit(weights, outcome):
            return float(weights @ (outcome - outcome.mean()))
        row["gain_ab"] = row["gain"] = benefit(w, b)
        row["success_gain"] = benefit(w, pb)
        if symmetric:
            row["gain_ba"] = benefit(z, a)
            row["gain"] = (row["gain_ab"] + row["gain_ba"]) / 2
            row["success_gain"] = (row["success_gain"] + benefit(z, pa)) / 2
    return row


def _extreme(info, pilot, fresh, a, b):
    # Cost90 is the sole prespecified objective for selecting the extreme pair.
    low, high = int(a.argmin()), int(a.argmax())
    row = dict(**info, eligible=int(low != high), best=None, worst=None,
               pilot_gap=None, fresh_gap=None, direction=None, success8_gap=None,
               success32_gap=None, best_only=None, worst_only=None, p_exact=1.0)
    if low == high:
        return row
    s, r = pilot["success"], fresh["success"]
    x = int(np.sum(r[:, high] > r[:, low]))
    y = int(np.sum(r[:, high] < r[:, low]))
    p = min(1.0, 2*sum(math.comb(x+y, j) for j in range(min(x, y)+1)) / 2**(x+y))
    row.update(best=high, worst=low, pilot_gap=a[high]-a[low],
               fresh_gap=b[high]-b[low], direction=int(np.sign(b[high]-b[low])),
               success8_gap=s[:, high].mean()-s[:, low].mean(),
               success32_gap=r[:, high].mean()-r[:, low].mean(),
               best_only=x, worst_only=y, p_exact=p)
    return row


def _holm(rows):
    running = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p_exact"])):
        running = max(running, min(1.0, (len(rows)-i)*row["p_exact"]))
        row.update(p_holm=running, reject_05=int(running <= .05))


@lru_cache(maxsize=24)
def _weights(n):
    # Reuse the same resamples across metrics. No individual candidate resampling.
    return np.random.default_rng(140101+n).multinomial(n, np.full(n, 1/n), size=BOOT)


def _aggregate(rows):
    n = len(rows)
    counts = {k: sum(row[k] for row in rows)
              for k in ("comparable", "agree", "disagree", "tie_a", "tie_b", "tie_both")}
    nfree = sum(r["comparable"] > 0 for r in rows)
    totals = dict(n=n, pairs=15*n, n_comparable=nfree,
                  n_top1=sum(r["top1"] is not None for r in rows), **counts)
    for k in ("tie_a", "tie_b", "tie_both"):
        totals[k+"_rate"] = counts[k]/(15*n)
    keys = ("coverage", "scene_coverage", "agreement", "top1", "gain", "success_gain")
    x = np.asarray([[r[k] if k != "scene_coverage" else float(r["comparable"] > 0)
                     for k in keys] for r in rows], dtype=float)
    weights = _weights(n)
    valid = np.isfinite(x)
    numer = weights @ np.nan_to_num(x)
    denom = weights @ valid.astype(float)
    for j, k in enumerate(keys):
        vals = x[valid[:, j], j]
        totals[k] = float(vals.mean()) if len(vals) else None
        mask = denom[:, j] > 0
        ci = (np.quantile(numer[mask, j]/denom[mask, j], [.025, .975])
              if len(vals) > 1 else (None, None))
        totals[k+"_lo"], totals[k+"_hi"] = ci
    for k in ("gain_ab", "gain_ba"):
        totals[k] = float(np.mean([r[k] for r in rows])) if rows[0][k] is not None else None
    return totals


def run(refs, extra, meta, out):
    """Return summary rows and write three CSVs plus a field guide to out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, extremes = [], []
    if len({(m["task"], m["group"], m["k"]) for m in meta}) != len(meta):
        raise ValueError("Duplicate scene identity")
    if not set(extra) <= set(range(len(meta))):
        raise ValueError("Confirmation index outside the scene table")
    for i, m in enumerate(meta):
        if m["k"] < 10 and i not in extra:
            continue
        info = dict(index=i, **{k: m[k] for k in IDENTITY})
        pilot = {k: np.asarray(refs[k][i]) for k in METRICS}
        full = {k: _mean(pilot, k, 8) for k in METRICS}
        if m["k"] >= 10:
            a, b = ({k: _mean({k: pilot[k][s]}, k, 4) for k in METRICS}
                    for s in (slice(0, 4), slice(4, 8)))
            for k in METRICS:
                rows.append(dict(**info, phase="split4", metric=k,
                                 **_compare(a[k], b[k], a["success"], b["success"], True)))
                if k != "cost90":
                    rows.append(dict(**info, phase="same8", metric=k,
                                     **_compare(full["cost90"], full[k])))
        if i in extra:
            fresh = {k: np.asarray(extra[i][k]) for k in METRICS}
            check = {k: _mean(fresh, k, 32) for k in METRICS}
            for k in METRICS:
                rows.append(dict(**info, phase="fresh32", metric=k,
                                 **_compare(full[k], check[k], full["success"], check["success"])))
                if k != "cost90":
                    rows.append(dict(**info, phase="same32", metric=k,
                                     **_compare(check["cost90"], check[k])))
            extremes.append(_extreme(info, pilot, fresh, full["cost90"], check["cost90"]))
    if not extremes or not any(r["phase"] == "split4" for r in rows):
        raise ValueError("Expected both the main and selected confirmation panels")
    _holm(extremes)
    strata = {}
    for r in rows:
        for t, g, b in product(("all", r["task"]), ("all", r["group"]), ("all", r["backend"])):
            strata.setdefault((r["phase"], r["metric"], t, g, b), []).append(r)
    summary = []
    for (phase, metric, task, group, backend), subset in strata.items():
        aggregates = _aggregate(subset)
        report = dict(phase=phase, metric=metric, task=task, group=group, backend=backend,
                      **aggregates)
        # Keep the confirmation family separate even when an anchor also occurs in split4.
        ext = []
        if phase == "fresh32" and metric == "cost90":
            ids = {r["index"] for r in subset}
            ext = [e for e in extremes if e["index"] in ids and e["eligible"]]
        report.update(extreme_eligible=len(ext) if phase == "fresh32" and metric == "cost90" else None,
                      extreme_same=sum(e["direction"] == 1 for e in ext) if ext else None,
                      extreme_tied=sum(e["direction"] == 0 for e in ext) if ext else None,
                      extreme_reverse=sum(e["direction"] == -1 for e in ext) if ext else None,
                      extreme_holm=sum(e["reject_05"] for e in ext) if ext else None)
        summary.append(report)
    for name, data in (("summary", summary), ("scenes", rows), ("extremes", extremes)):
        _write(out/f"reference14_{name}.csv", data)
    (out/"reference14_fields.md").write_text(FIELDS, encoding="utf-8")
    return summary


FIELDS = """# 参考排序复现性字段说明

summary 为分组结果，scenes 为逐场景明细，extremes 为精选场景的极端候选复核。
index 是输入行号，k 是组内编号。task、group、backend 中的 all 表示汇总。
每个独立场景等权。不同分组有重叠，不能把汇总行再相加。空值表示不适用或无有效观测。

## 比较方式

- split4 仅使用组内编号从 10 起的场景。A 为前四次，B 为后四次。
- fresh32 使用全部精选场景。A 为先导八次，B 为全新三十二次。只更新未来随机流，
  不增加独立场景。精选结果不可外推到总体。
- same8 和 same32 在同一批续跑内比较评价定义。A 为 cost90，B 为 metric 标注的目标。
  前者使用主检验场景的八次，后者使用精选场景的新三十二次。两行均不估计跨批选择收益。
- cost90 是成功效用，失败为零，成功随用时从 1 线性降到 0.9。success 为成功概率，
  g990 是从分叉时刻起算的 0.99 折扣回报。候选均值四舍五入到小数点后十二位后判断平局。

## 样本、排序和选择

- n 是独立场景数。pairs 是候选对总数，每个场景有十五对。tie_a、tie_b 包含双方均平的
  tie_both。以 _rate 结尾的字段是这些对数占全部候选对的比例。
- comparable 是双方均非平局的对数，agree、disagree 记录其中的同向和逆向对数。
  coverage 是 comparable 占全部对的比例。n_comparable 是至少有一对可比较的场景数，
  scene_coverage 是其占比。agreement 先在场景内算可比较对的同向比例，再对有效场景取平均。
- top1 在两侧均有区分度的 n_top1 个场景计算。两侧并列最高时各自独立均匀抽取，
  汇报选中同一个候选的期望概率。完全平局的场景仍计入收益。
- gain_ab 是 A 最高分候选在 B 上相对六选一均匀随机的平均收益。gain_ba 交换两侧。
  split4 的 gain 取两方向平均，fresh32 只用先导选、独立批次评。success_gain 采用相同选择，
  改用成功率差评价。gain 以对应 metric 为单位，成功率差乘一百得到百分点。
- _lo 和 _hi 是在所列分组内按独立场景重抽五千次的百分位 95% 区间。只用有效样本，
  仅一个有效场景时留空。未校正多重比较，亦未对后端差异作因果解释。

## 精选场景的独立检验

先导 cost90 均值最大和最小者分别为 best、worst，并列时取最小编号。先导全平的
eligible 为零，不强行选对，原始检验概率置一并保留在校正家族。pilot_gap 和 fresh_gap
是这对候选两批次的平均效用差，均按先导最好减最差。direction 用正一、零、负一表示
独立批次复现、平局或反转。success8_gap、success32_gap 是同方向的成功率差。
best_only、worst_only 是新批次中仅一方成功的次数。p_exact 为这些不一致配对的双侧
精确二项检验，p_holm 对全部精选场景各一个检验执行 Holm 校正。reject_05 表示校正后
达到 0.05 门槛，检验对象是成功率差。汇总字段 extreme_eligible、extreme_same、
extreme_tied、extreme_reverse、extreme_holm 依次为可选对、复现、平局、反转及通过校正的场景数。
"""
