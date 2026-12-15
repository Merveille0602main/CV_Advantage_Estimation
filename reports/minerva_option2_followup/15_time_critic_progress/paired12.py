"""Paired time-window diagnostic using only archived stage 12 observations.

Run with python -B paired12.py [--archive PATH_TO_12_difficulty_survey].
Never import or execute scripts from the archive. No simulation or model fitting.
"""
from pathlib import Path
import argparse
import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
D = HERE.parent / '12_difficulty_survey'
M = HERE.parent / '13_credit'
OUT = HERE / 'paired12'
ARCHIVE = ROOT / 'artifacts' / 'archive12'
sys.path[:0] = list(map(str, (ROOT / 'src', D, M)))
from learner import ValuePredictor, ck, wf, src, file_hash, GROUPS, GAMMAS
from protocol import IDS, seed

H = np.array([10, 20, 40, 60, 100, 200])
TASK = {0: '双杯', 5: '入篮', 2: '微波炉'}
GROUP = {'test': '常规测试', 'contact_test': '入篮接触测试', 'dev': '开发', 'contact_dev': '入篮接触开发'}
GAMMA = ('success', 'g990')
BOOT = 10000
HZ = 20


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def save_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_audit(t):
    digests, init_hashes = {}, set()
    for group in ('train', 'screen'):
        for i in GROUPS[group]:
            path = src(group, t, i)
            with np.load(path) as z:
                init_hashes.add(str(z['init_hash']))
            digests[f'{group}/{i}'] = file_hash(path)
    check(len(init_hashes) == 30, 'training split')
    return digests, init_hashes


def read_group(archive, group, t, trained, source_files):
    folder = archive / group / f'{t:02d}'
    test = group.endswith('test')
    R = 8 if test else 4
    ids = IDS[36:] if test else IDS[30:36]
    paths = [folder / f'i{i:02d}_r{r:02d}.npz' for i in ids for r in range(R)]
    check(set(paths) == set(folder.glob('i*_r*.npz')), folder)
    rows, hashes = [], set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            z = {k: data[k] for k in data.files}
        i, b, r = (int(z[k]) for k in ('init', 'b', 'rep'))
        hsh = str(z['init_hash'])
        check(path.name == f'i{i:02d}_r{r:02d}.npz' and int(z['task']) == t, path)
        check(hsh not in trained and z['horizon'] == 520 and b > 0, path)
        check(z['key0'] == z['key1'] and str(z['key0']) != 'unreached', path)
        if r == 0:
            anchor = z
            hashes.add(hsh)
        for k in ('key0', 'init_hash', 'b', 'fixture_position', 'fixture_quaternion'):
            check(np.array_equal(z[k], anchor[k]), (path, k))
        # Same pre-decision state, encoded observation and executed prefix in A and B.
        for name in 'xca':
            stop = b + int(name != 'a')
            check(np.array_equal(z[name+'0'][:stop], z[name+'1'][:stop]), (path, name))
        check(not np.array_equal(z['a0'][b:b+20], z['a1'][b:b+20]), path)
        T, ok = [], []
        feats, remaining = [], []
        for j in '01':
            length, success = int(z['T'+j]), int(z['ok'+j])
            T.append(length)
            ok.append(success)
            check(b + 20 < length <= 520 and success in (0, 1) and (success or length == 520), path)
            for k, dim in zip('xca', (8, 96, 7)):
                attr = k + j
                stop = b + 20 + int(k != 'a')
                check(z[attr].shape == (length + int(k == 'x'), dim), (path, attr))
                check(np.array_equal(z[attr][:stop], anchor[attr][:stop]), (path, attr, 'prefix'))
                check(np.isfinite(z[attr]).all(), (path, attr, 'finite'))
            if 'pair' in z:
                check(np.array_equal(z['a'+j][b:b+20], z['candidates'][z['pair'][int(j)]]), path)
            # Slot zero supplies the common baseline. Unused terminal slots point
            # to the baseline and are always replaced with the realized return.
            idx = b + np.r_[0, H]
            idx[idx >= length] = b
            x, c = z['x'+j], z['c'+j]
            feats.append(np.column_stack([x[idx], x[idx-1], c[idx]]))
            remaining.append(520 - idx)
        rep_seed = seed(t, i, 3, r + (50 if group.startswith('contact') else 0))
        source_files.append(dict(path=str(path.relative_to(archive)), sha256=file_hash(path),
                                 init_hash=hsh, key=str(z['key0']), b=b, suffix_seed=rep_seed))
        rows.append(dict(init=i, b=b, rep=r, hsh=hsh, T=T, ok=ok, feats=feats, remaining=remaining))
    check(len(hashes) == len(ids), 'duplicate initial state')
    return rows, R


def score(t, rows, R, digests, models):
    cat = json.loads((D / 'catalog.json').read_text())[str(t)]
    N = len(rows) // R
    results = {}
    X = SimpleNamespace(obs=np.array([a['feats'] for a in rows]).reshape(-1, 112),
                        remaining_steps=np.array([a['remaining'] for a in rows]).ravel(),
                        task_id=f'{cat[0]}_{cat[1]}', policy_id=wf.POLICY)
    b = np.array([a['b'] for a in rows]).reshape(N, R, 1)
    T = np.array([a['T'] for a in rows]).reshape(N, R, 2)
    ok = np.array([a['ok'] for a in rows]).reshape(N, R, 2)
    d = (T - b)[..., None]
    terminal = d <= H
    check(not terminal[..., :2].any(), 'unexpected terminal in prefix')
    for lab in GAMMA:
        gamma = GAMMAS[lab]
        for td in (5, 10):
            preds = []
            for s in range(3):
                pth = ck(t, lab, 'fusion', td, s)
                model = ValuePredictor(pth)
                c = model.checkpoint
                check((c['gamma'], c['seed'], c['mode'], c['n']) == (gamma, s, 'fusion', td), pth)
                check(c['data_hashes'] == digests, (pth, 'training mismatch'))
                models[str(pth.relative_to(ROOT))] = file_hash(pth)
                v = model.predict(X).astype(np.float64).reshape(N, R, 2, len(H)+1)
                # Identical inputs must have identical scores. Allow only FP32 GEMM error.
                check(np.allclose(v[..., 0, 0], v[..., 1, 0], atol=1e-6, rtol=0), 'baseline')
                check(np.allclose(v[..., :3], v[:, :1, :, :3], atol=1e-6, rtol=0), 'repeats')
                v[..., :3] = v[:, :1, :, :3].copy()
                pred = np.where(terminal, ok[..., None] * gamma**(d-1), gamma**H * v[..., 1:])
                preds.append(pred - v[..., :1, :1])
            results[f'{lab}_td{td}'] = np.mean(preds, axis=0)
    return results, T, ok, terminal


def mean(a):
    z = np.asarray(a)
    count = np.isfinite(z).sum(axis=-1)
    return np.nansum(z, axis=-1) / np.where(count, count, np.nan)


def ci(v, draws):
    samples = mean(v[draws])
    if not np.any(np.isfinite(samples)):
        return None, None
    return np.nanquantile(samples, [0.025, 0.975])


def value(v):
    return float(v) if np.isfinite(v) else None


def contrast(y):
    return y[..., 0] - y[..., 1]


def compare(t, group, rows, R, results, T, ok, terminal, outputs):
    summary, individual, raw = outputs
    N = T.shape[0]
    rng = np.random.default_rng(20261215 + t)
    draws = rng.integers(0, N, size=(BOOT, N))
    # Integer utility units make ties exact for references based on 3 or 7 runs.
    cost = ok * (5190 - (T-1))
    def other(a):
        return (a.sum(axis=1, keepdims=True) - a) / (R-1)
    ref = other(cost) / 5190
    gap = contrast(other(cost)) / 5190
    check(np.allclose(gap, contrast(ref)), 'reference units')
    succ_gap = contrast(other(ok))
    for method, scores in results.items():
        baseline = np.sign(contrast(scores[..., list(H).index(20)]))
        base = dict(gain=mean(gap*baseline/2),
                    accuracy=mean(np.where(gap!=0, (1+baseline*np.sign(gap))/2, np.nan)))
        for k, h in enumerate(H):
            s = scores[..., k]
            direction = np.sign(contrast(s))
            correct = (1 + direction * np.sign(gap)) / 2
            acc = np.where(gap != 0, correct, np.nan)
            strong = np.where(np.abs(gap) >= 0.02, correct, np.nan)
            gain = gap * direction / 2
            term = terminal[..., k]
            by_init = {'accuracy': mean(acc), 'strong_accuracy': mean(strong),
                       'gain': mean(gain), 'success_gain': mean(succ_gap * direction / 2),
                       'terminal_rate': mean(term.mean(axis=-1)),
                       'either_terminal_rate': mean(term.any(axis=-1))}
            by_init.update({f'{m}_change_vs20': by_init[m]-base[m] for m in ('gain','accuracy')})
            shared = dict(group=group, task=t, method=method, h=int(h), seconds=h/HZ)
            rec = dict(**shared, n_init=N, repeats=R, n_folds=N*R, n_comparable=int(np.isfinite(acc).sum()),
                       n_comparable_init=int(np.isfinite(by_init['accuracy']).sum()),
                       n_strong=int(np.isfinite(strong).sum()), n_strong_init=int(np.isfinite(by_init['strong_accuracy']).sum()))
            for metric, data in by_init.items():
                rec[metric] = value(mean(data))
                if metric in ('accuracy', 'gain', 'accuracy_change_vs20', 'gain_change_vs20'):
                    rec[metric+'_lo'], rec[metric+'_hi'] = ci(data, draws)
            summary.append(rec)
            for i in range(N):
                item = rows[i*R]
                entry = dict(**shared, init=item['init'], b=item['b'], init_hash=item['hsh'])
                individual.append(dict(**entry, n_comparable=int(np.isfinite(acc[i]).sum()),
                                       n_strong=int(np.isfinite(strong[i]).sum()),
                                       **{m:value(x[i]) for m,x in by_init.items()}))
                for r in range(R):
                    raw.append(dict(**entry, rep=r, score0=s[i,r,0], score1=s[i,r,1], ref0=ref[i,r,0], ref1=ref[i,r,1],
                                    ref_gap=gap[i,r], accuracy=value(acc[i,r]), gain=gain[i,r],
                                    terminal0=int(term[i,r,0]), terminal1=int(term[i,r,1])))


def report(summary):
    lines = [
        "# 回看更久，能否更好地评价原先的 20 步？",
        "",
        "这是旧双候选数据的补充诊断。每次固定前 20 步，把一条已记录的经历用于评分，其余独立续跑用于评价。原策略在第 20 步后继续闭环控制。加长窗口可以看见后续的发展，也会引入新的动作随机性。在同一条经历中提前看到成功，同样可能改变排序。",
        "",
        "**不能据此认定长片段本身评分更准。** 所有窗口共用同一对 20 步候选，10 步是提前预测，40、60、100、200 步则观察了原候选结束之后的行为。这里的参考仍评价前 20 步，没有给每段完整的 100 步行为单独复验。不能与三任务六候选主表直接拼接。",
        "",
        "## 实验设置",
        "",
        "- 控制频率为 20 Hz。所有方法都使用同一套双帧机器人状态和 96 维视觉上下文、剩余时长、相同任务的原有三个训练种子。成功奖励不折扣，另有折扣 0.99 的对照。两者分别采用五步和十步训练目标。训练步长与评分窗口分开变化。",
        "- 单次只输入一条记录。未终止时用窗口末端的折扣 Value 减去共同起点的 Value。提前成功时用实际成功那一步的折扣奖励替代末端估值，超时按失败处理。三个模型的分数取均值。",
        "- 常规测试每个初态有两名候选，各有八条后续记录。每轮各取一条同随机种子的后续经历给分，按其余七次终局的平均 cost90 独立评价，轮流留出八次。开发集每轮用另外三次。失败的参考分是零，成功按完成的绝对步数从 1 降至 0.9。",
        "- 排序跳过同轮参考平局，模型平局给半分。收益是按分数选一段相比随机二选一多得的平均 cost90，含参考平局，模型平局均匀选取。先在初态内平均，再对初态等权平均。强差指参考差值至少 0.02。终止占比按纳入评分的单条候选经历统计。另列至少一段到达终局的配对占比，避免把已知成败的判断能力归于 Value。",
        "- 每个分组内按初态成组重采样一万次，区间取两侧各 2.5% 分位点。各窗口差值用同一批初态配对估计。多次留一的标签重叠，不能把轮次当独立样本。区间未校正多重比较，也未对训练随机性或有限续跑重新抽样。",
        "- 普通测试仅有双杯与入篮。入篮接触专项与常规组复用同一批初态，在第二次闭合附近从六候选中按命令距离取相差最远的两段，分开报告。微波炉只有开发记录。各任务的测试与开发初态都未用于这些 Value 的训练。",
        "",
        "## 各组结果",
        "",
        "每格依次给出排序准确率和相对随机二选一的平均 cost90 收益。强差初态指至少有一轮达到门槛。名义时长遇到终止时截短。",
        "",
    ]
    for group in GROUP:
        for t in TASK:
            entries = [a for a in summary if a['task']==t and a['group']==group]
            if not entries:
                continue
            row = entries[0]
            label = TASK[t] + (' · 接触专项' if group.startswith('contact') else '')
            label += ' · ' + ('测试' if group.endswith('test') else '开发')
            lines.extend([
                f"### {label}",
                "",
                f"共 {row['n_init']} 个初态，{row['n_comparable_init']} 个可比，{row['n_strong_init']} 个存在强差。总计 {row['n_folds']} 个留一轮次，其中 {row['n_comparable']} 个可比。",
                "",
                "| 训练设置 | " + " | ".join(f"{h} 步 · {h/HZ:g} 秒" for h in H) + " |",
                "|---|" + "---:|" * len(H),
            ])
            for key, name in [('success', '纯成功'), ('g990', '折扣 0.99')]:
                for n in (5,10):
                    vals = [x for x in entries if x['method']==f'{key}_td{n}']
                    cells = [f"{x['accuracy']:.1%} / {x['gain']:+.5f}" if x['accuracy'] is not None else '无可比' for x in vals]
                    lines.append(f"| {name} TD-{n} | " + " | ".join(cells) + " |")
            lines.extend(["| 终止占比 | " + " | ".join(f"{x['terminal_rate']:.1%}" for x in vals) + " |",
                          "| 至少一段终止 | " + " | ".join(f"{x['either_terminal_rate']:.1%}" for x in vals) + " |", ""])
    lines.extend([
        "## 复核与复现",
        "",
        "从项目虚拟环境执行 `python -B paired12.py`。默认读取仓库根目录下的 `artifacts/archive12/`。也可用 `--archive` 指定原始 `12_difficulty_survey` 目录。仅读取归档数据，使用项目现有模型在本机 CPU 推理。",
        "",
        "程序校验初态指纹、场景布局、分叉仿真状态摘要、候选共享前缀、每个候选跨重复的前 20 步动作和端点观测一致性、训练集与初态无交叉、模型训练源文件哈希相符。后缀种子按原采集程序的固定规则推算。共读取 432 个双候选文件，使用 36 个已训练模型。",
        "",
        "- [汇总与区间](summary.csv) 含相对 20 步的成对差、强差排序及成功率收益。",
        "- [逐初态](by_init.csv) 和 [逐轮次](folds.csv) 用于复算。单轮标签已排除该轮结果。",
        "- [轨迹记录](sources.csv) 和 [模型哈希](models.json) 用于追踪输入。",
        "",
    ])
    (OUT/'README.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default=ARCHIVE, type=Path)
    archive = parser.parse_args().archive.resolve()
    torch.set_num_threads(1)
    outputs = ([], [], [])
    source_files, models = [], {}
    for t in TASK:
        digests, trained = training_audit(t)
        seen = {}
        for group in GROUP:
            if (t == 2 and group.endswith('test')) or (t != 5 and group.startswith('contact')):
                continue
            rows, R = read_group(archive, group, t, trained, source_files)
            keys = {x['hsh'] for x in rows}
            if group.startswith('contact'):
                check(keys == seen[group[8:]], 'contact matches the regular subset')
            if group.endswith('dev'):
                check(not keys.intersection(seen.get('test', set())), 'development overlap')
            seen[group] = keys
            compare(t, group, rows, R, *score(t, rows, R, digests, models), outputs)
            print(t, group, len(keys), 'initial states checked', flush=True)
    check(len(source_files) == len({x['suffix_seed'] for x in source_files}) == 432, 'seeds')
    OUT.mkdir(exist_ok=True)
    # Retain the published 10–100 step diagnostic when extending to 10 s.
    if (OUT/'summary.csv').is_file():
        with (OUT/'summary.csv').open() as f:
            before = list(csv.DictReader(f))
        key = lambda r: tuple(str(r[k]) for k in ('task','group','method','h'))
        lookup = {key(r):r for r in outputs[0]}
        for r in before:
            if key(r) in lookup:
                for metric in ('accuracy','gain','terminal_rate'):
                    check(abs(float(r[metric])-lookup[key(r)][metric]) < 1e-8, (key(r), metric))
    save_csv('summary.csv', outputs[0])
    save_csv('by_init.csv', outputs[1])
    save_csv('folds.csv', outputs[2])
    save_csv('sources.csv', source_files)
    (OUT/'models.json').write_text(json.dumps(models, indent=2) + '\n')
    report(outputs[0])
    print('COMPLETE', len(outputs[0]), 'summaries,', len(outputs[2]), 'held-out folds')


if __name__ == '__main__':
    main()
