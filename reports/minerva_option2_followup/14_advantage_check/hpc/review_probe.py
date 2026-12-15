"""Check a completed native probe before granting the independent collection lanes access."""
import subprocess, re, json, os, statistics
from pathlib import Path
r=Path(os.environ['VLA_ROOT'])
m=r/'manifests'
jid=(m/'test5090.id').read_text().strip().split(';')[0]
assert jid.isdigit()
state=subprocess.check_output(['sacct','-nXP','-j',jid,'-o','JobID,Partition,State,ExitCode'],text=True).strip().splitlines()
if state!=[f'{jid}|gpu_5090|COMPLETED|0:0']:
    raise RuntimeError('Probe not successful: '+str(state))
log=(m/f'test5090-{jid}.out').read_text()
assert 'GPU5090_PROBE_PASS' in log.splitlines()
elapsed=[]
for t in [0,5,2]:
    lines=(m/f'test5090-{jid}-{t}.log').read_text().splitlines()
    assert any(line.startswith('GPU_CHECK NVIDIA GeForce RTX 5090') for line in lines)
    assert any(line.startswith('RENDERER NVIDIA GeForce RTX 5090') for line in lines)
    assert any(line.startswith('MINERVA_POLICY_GPU NVIDIA GeForce RTX 5090') for line in lines)
    assert any(line.startswith('TRAIN_STEP_OK') for line in lines)
    assert any(line.startswith('SCORE_CHECK_PASS 180') for line in lines)
    assert f'GPU5090_TASK_PASS {t}' in lines
    times=[line.split() for line in lines if line.startswith(f'GPU_TIMING {t} ')]
    assert len(times)==2 and times[0][5:]==times[1][5:]
    elapsed.append(statistics.mean(float(x[4]) for x in times))
plan=json.loads((m/'plan.json').read_text())
assert len(plan['base'])==164 and len(plan['frozen_wsl'])==136
plan.update(validated=True,probe=jid)
(m/'plan.next').write_text(json.dumps(plan,indent=1))
(m/'plan.next').replace(m/'plan.json')
(m/'gpu-tested.ok').write_text(json.dumps(dict(probe=jid,average_seconds=elapsed)))
print('GPU_GATE_PASS',jid,'mean_seconds',elapsed,flush=True)
