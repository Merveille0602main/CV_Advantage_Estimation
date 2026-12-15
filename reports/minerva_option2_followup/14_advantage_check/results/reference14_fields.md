# 参考排序复现性字段说明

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
