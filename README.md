# MINERVA 机器人行为片段的 Advantage 评估

给定同一个物理状态和相同的控制器记忆，MINERVA 产生六段不同的 1 秒行为。我们用已经发生的轨迹给候选打分，再用独立仿真续跑检验选中的行为能得到多少回报。实验覆盖双杯分放、双物入篮和杯入微波炉后关门三个任务。

**[最新三项实验与完整报告](reports/minerva_option2_followup/16_multiscale/README.md)**　[实验一 Word 报告](docs/time-scale-conflicts.docx)　[交互式场景查看器](reports/minerva_option2_followup/16_multiscale/explore.html)　[复算说明](reports/minerva_option2_followup/16_multiscale/RUN.md)

## 第 16 轮　观察时间与评分稳定性

这一轮固定纯成功 TD-5，比较同一段行为在不同时间窗口下的评分。给单条历史经验打分时，固定 5 秒在本轮七种方法中取得最高的单段 AUROC（0.584）。同一起点有多个已执行候选时，四窗口等权平均提高了整体排序正确率，但选中收益没有明确提高。

| 实验 | 主要发现 | 结果 |
|---|---|---|
| 一　时间尺度冲突与误判 | 465 个可分类片段中，207 个在 1 秒与 5 秒时判断相反，其中 127 个被纠正，80 个被改错。 | [判断变化](reports/minerva_option2_followup/16_multiscale/results/conflicts/transitions.csv)、[进展窗口交叉评价](reports/minerva_option2_followup/16_multiscale/results/conflicts/metrics.csv) |
| 二　后续策略与 Value 模型 | 24 个场景新增 576 条配对续跑。119 段中有 53 段随续跑改变判断。后续轨迹占五秒分数波动的 73.0%，这个比例不能用来归因误判次数。 | [四轮判断](reports/minerva_option2_followup/16_multiscale/results/repeat/votes.csv)、[波动分解](reports/minerva_option2_followup/16_multiscale/results/repeat/stability.csv) |
| 三　多尺度 Advantage | 等权融合把同起点排序正确率从 54.47% 提高到 59.08%。在 24 个场景的重复实验中，更换第一名的比例从 59.7% 降至 30.6%。 | [七种方法](reports/minerva_option2_followup/16_multiscale/results/blend/metrics.csv)、[配对区间](reports/minerva_option2_followup/16_multiscale/results/blend/contrasts.csv)、[选择稳定性](reports/minerva_option2_followup/16_multiscale/results/repeat/choice_stability.csv) |

主评价使用原有的 240 个场景。重复续跑使用其中有针对性地选出的 24 个场景。新增的后续轨迹用于检验评分稳定性，不能视为对新初态的独立验证。

## 第 15 轮　观察窗口与 Value 学习

**[第 15 轮报告](reports/minerva_option2_followup/15_time_critic_progress/README.md)**　[分任务数据表](reports/minerva_option2_followup/15_time_critic_progress/TABLES.md)　[Word 研究报告](docs/value-advantage.docx)　[复现说明](reports/minerva_option2_followup/15_time_critic_progress/RUN.md)

在同一批 240 个留出场景上，固定用纯成功奖励训练 TD-5。模型看完 5 秒后，选中候选的平均参考效用比只看 1 秒时多 0.02139，按场景配对的 95% 区间为 0.00818 至 0.03537。把所有可比候选对都算进去时，排序准确率没有同步提高。

| 观察窗口 | 控制步数 | 组内居中 AUROC | AP | 同起点排序准确率 | 相对随机的选择收益 |
|---|---:|---:|---:|---:|---:|
| 1 秒 | 20 | 0.562 | 0.616 | 55.1% | 0.00625 |
| 2 秒 | 40 | 0.616 | 0.652 | 56.8% | 0.01606 |
| 3 秒 | 60 | 0.631 | 0.674 | 56.8% | 0.01990 |
| 5 秒 | 100 | 0.685 | 0.710 | 54.5% | 0.02764 |

- **同组比较**使用六个候选的相对分数。5 秒时，双头融合 TD-5 的 AUROC 为 0.695，AP 为 0.725。折扣 0.99 的 TD-5 在同起点排序上达到 64.5%。
- **单段标注**只使用该段的原始 Advantage。5 秒时，MC 的 AUROC 为 0.632，双头效用差为 0.629。两种方法非常接近。[单段结果](reports/minerva_option2_followup/15_time_critic_progress/results/full/single.csv)
- **任务进展**可辅助核对最终回报。物理量只在 7 个测试场景中分出 20 对候选，单靠进展标签不足以判定模型优劣。[覆盖统计](reports/minerva_option2_followup/15_time_critic_progress/results/progress/coverage.csv)

候选本身始终为 20 步。更长的窗口包含原策略接管后的行为，每个候选另采一条独立评分轨迹，未使用建立参考效用的八次续跑。5 秒时有 330 段已经成功。在六段均未成功的 183 个场景中，纯成功 TD-5 的 AUROC 仍从 0.547 提升至 0.688。以上均为离线评价，不能推断执行前就能选出最佳动作，或重训后策略成功率会提高。

## 如何阅读

| 想了解的内容 | 入口 |
|---|---|
| 初态、采样时刻和六个候选的生成方式 | [评价集](docs/evaluation-set.docx) |
| 三种参考评分、同起点排序与分类指标 | [评价方法](docs/evaluation-method.docx) |
| 架构、损失曲线、IQL、两种 SARSA 和七个观察窗口 | [更新版 Word](docs/value-advantage.docx) 与 [原有三种输入对照](docs/short-windows.docx) |
| 每个任务的模型对照 | [交互热力图](reports/minerva_option2_followup/15_time_critic_progress/explore.html) 与 [完整指标](reports/minerva_option2_followup/15_time_critic_progress/results/full/metrics.csv) |
| 先前的 20 步实验和参考稳定性检验 | [第 14 轮报告](reports/minerva_option2_followup/14_advantage_check/README.md) 与 [六候选查看器](reports/minerva_option2_followup/14_advantage_check/explore.html) |

下载或克隆后用浏览器打开 HTML 即可离线查看。Word 的数据链接按仓库相对路径保存，请保留目录结构。第 14 至 16 轮复用了同一测试集，跨轮比较时需要考虑这一点。

## 复算与测试

从仓库根目录执行。轻量核验只需 Python 和 NumPy，不需要 GPU、模拟器或模型权重。下面使用 Python 3.12 和 Linux 或 WSL，命令不会提交集群作业。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/verify_results.py
python scripts/verify_stage15.py
python scripts/verify_stage15.py --full
python reports/minerva_option2_followup/16_multiscale/verify16.py --full
```

前两项检查第 14 轮和第 15 轮的发布数据、候选索引及关键指标。第三项复核第 15 轮的统计、报告表和交互页。最后一项检查第 16 轮冻结输入，执行 16 个测试，并在临时目录重建和比对 21 张统计表。以上复算不重新训练网络，也不重新生成物理轨迹。

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

训练、物理回放和从原始记录重建第 14 轮结果另需本地数据。详见[第 14 轮复现说明](reports/minerva_option2_followup/14_advantage_check/REPRODUCE.md)和[第 15 轮复现说明](reports/minerva_option2_followup/15_time_critic_progress/RUN.md)。

## 代码与数据边界

| 目录 | 内容 |
|---|---|
| [src/advantage](src/advantage) | 轨迹定义、特征拼接、价值网络、TD 和 MC 目标及评分 |
| [第 12 轮](reports/minerva_option2_followup/12_difficulty_survey) | 训练轨迹读取、策略控制、仿真适配与快照恢复 |
| [第 13 轮](reports/minerva_option2_followup/13_credit) | 任务补采、奖励定义、六候选采集和参考标签协议 |
| [第 14 轮](reports/minerva_option2_followup/14_advantage_check) | 候选元数据、终局、原始评分及 [Slurm 运行脚本](reports/minerva_option2_followup/14_advantage_check/hpc) |
| [第 15 轮](reports/minerva_option2_followup/15_time_critic_progress) | 独立续跑、价值学习、物理进展、统计检验和[冻结分数](reports/minerva_option2_followup/15_time_critic_progress/results/frozen) |
| [第 16 轮](reports/minerva_option2_followup/16_multiscale) | 时间尺度冲突、重复续跑、多尺度融合、[交叉评分数据](reports/minerva_option2_followup/16_multiscale/results/repeat/crossed.npz)与复核代码 |
| [scripts](scripts) 与 [tests](tests) | 离线复核入口、数据完整性和算法测试 |

第 14 轮共 300 个独立场景，其中 60 个用于诊断。其余 240 个场景的 1,440 个候选用于第 15 轮和第 16 轮主评价。分类只使用参考效用与同组均值相差至少 0.02 的 465 段。排序覆盖 225 个场景的 3,300 对，选择收益覆盖全部 240 个场景。参考标签与进展标签都不用于训练。

仓库包含可重算统计结果的冻结数组、标签、清单和表格。原始轨迹、控制器断点、训练权重和渲染缓存受 Git 忽略规则保护。复算第 16 轮统计不需要重新采集 576 条轨迹。完整迁移还需要单独保存 `artifacts/`、第 12 轮的 `screen/`、`train/`、`models/`，以及第 13 轮的 `sets/`、`train/`、`critics/`。外部 MINERVA、LIBERO 及其模型资源需要另行配置。
