# 复现说明

## 离线复核

在新克隆的仓库中，安装 Python 3.12 与 NumPy 后即可验证。复核命令不调用模拟器，也不连接超算。

```bash
python -m pip install -e .
python scripts/verify_stage15.py
python scripts/verify_stage15.py --full
```

默认核验 5 份冻结输入的文件摘要、数据划分、原有分数、每个候选的种子与时长，并独立复算 TD-5 的分类和收益。完整模式在临时目录重新生成 1 秒和长窗口的统计表、进展统计、报告表及交互页，浮点指标允许 1e-10 的绝对误差。

**复核范围**包括从预测到评价的步骤。输入来自第 14 轮的场景表与八次参考结果、第 15 轮的[两份冻结分数](results/frozen)、[物理判定与匹配清单](results/progress)和[旧双候选汇总](paired12/summary.csv)。保留既有视觉匹配，无需原始图像。验证不会重新训练模型、生成新候选、计算新视觉匹配或重建物理状态。

## 使用本地原始数据

在现有 WSL 项目根目录执行。复用第 12 至 14 轮的策略、融合特征、训练记录、批量评测和原始场景。模型、渲染数据及备份不在报告包内。脚本默认单线程，作业可断点续跑。下方命令不提交计费任务。

```bash
p=reports/minerva_option2_followup
z=$p/15_time_critic_progress
a=$PWD/artifacts/option2_stage15
py=$HOME/.cache/minerva-pilot-runtime/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B -m pytest -q -p no:cacheprovider "$z"
```

## 长窗口

旧双候选数据用 paired12.py 复核，需原项目清理前的第 12 轮归档。默认目录为 `artifacts/archive12/`，可用 `--archive` 指定原始路径。见[双候选复核说明](paired12/README.md)。

六候选续跑由 long15.py 读取 metadata.csv，按后端和编号选择测试初态，严格检查恢复处的物理状态、相机、观测特征、片段哈希和随机种子。每个场景分配到单独一路。下方单路示例复用已有断点。

```bash
bash "$p/13_credit/go.sh" "$PWD/$z/long15.py" "$PWD/$p/14_advantage_check/results/metadata.csv" "$a/extra" WSL 0 1
```

云端复用第 14 轮的 EGL 5090 环境，部署 hpc/long15.py、stage15/metadata.csv 及 stage15/extend15.sbatch。数组下标 0 至 7，每路 5 个进程，最多并发 4 个单卡分片。集群作业完成后，把 stage15/extra 中对应的 NPZ 同步到本地同一目录。WSL 与 EGL 分别有 456 和 984 条后续记录。两个来源的断点各自使用原始渲染环境。predict15.py 对每条记录回查原候选哈希，对照第 14 轮的十种评分。partial 模式用于调试，正式分表使用 egl、wsl 或 full 三种模式之一。

跨任务共用渲染器时相机校验曾失败，按任务隔离进程后全部通过。云端首批有 7 个分片在同一节点遇到 CUDA 初始化失败。排除该节点后只重试失败分片。8 个完成分片共用 41 分 57 秒卡时，失败尝试合计 74 秒。公开记录保留分片、次数、状态与用时，去掉账户和作业标识。

## 训练与进展提取

```bash
"$py" -B "$z/critic15.py" --out "$a/critics"
"$py" -B "$z/sampled15.py" --out "$a/critics"
"$py" -B "$z/longcritics15.py" --method iql
"$py" -B "$z/longcritics15.py" --method sarsa
"$py" -B "$z/longcritics15.py" --summarize
bash "$p/13_credit/go.sh" "$PWD/$z/physics15.py" --jobs 1
"$py" -B "$z/progress15.py"
```

## 评分、统计与汇总

```bash
"$py" -B "$z/predict15.py" one --extended
"$py" -B "$z/analyze15.py" one
"$py" -B "$z/verify_progress15.py"
"$py" -B "$z/summary15.py" one
```

全部 240 个场景的长窗口汇总按下方命令重建。所有配对统计均在同一批场景内重算。audit15.py 使用本次运行的两份云端核验记录。

```bash
mode=full
"$py" -B "$z/predict15.py" "$mode" --extended
"$py" -B "$z/analyze15.py" "$mode"
"$py" -B "$z/audit15.py"
"$py" -B "$z/summary15.py" "$mode"
"$py" -B "$z/visual15.py"
```

## 数据字典

- [延训损失](results/calibration/loss_curves.csv)按任务、训练种子和方法列出 Q 与 V 的平均损失，每 50 次更新记录一个区间。Word 训练曲线按 200 次更新和三个种子平均。

- metrics.csv 中的 h 是原始动作步数。h 为 0 的 qv 行只读取首个动作和起点状态，用于诊断当前动作的直接评价。target 行使用目标 Value 网络估算终点，其余行使用在线网络。
- one 为完整一秒测试，egl 和 wsl 分开列示两个渲染来源，full 需要同一批 240 场景的长窗口齐全。
- contrasts.csv 的差值按 model 减 baseline 计算。gain 是所选效用相对场景均值的变化，success_gain 对成功概率做相同比较。acc 是同场景非同分对的准确率，strong 另外要求参考效用差至少 0.02。AP 使用各唯一得分阈值处的非插值精确率。
- 进展表中缺值表示不能判优或未知，不填零。物体位置、接触和门角仅用于分析，未输入实际评分网络。
- calibration 只读训练集，审计延长训练在第 1,000 次的损失和在线网络参数是否精确复现。
