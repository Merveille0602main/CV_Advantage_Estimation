"""Offline recomputation of the published statistics in a temporary directory."""
from pathlib import Path
import argparse,csv,sys,os,subprocess,tempfile,math,shutil,json,hashlib
from typing import Sequence
D=Path(__file__).resolve().parent
R=D/'results'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def call(*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,'-B',*args],cwd=D,env=env,check=True)
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
def compare(p,q):
    left,right=table(p),table(q)
    if len(left)!=len(right):raise AssertionError((p,len(left),len(right)))
    for i,(l,r) in enumerate(zip(left,right)):
        if len(l)!=len(r):raise AssertionError((p,i))
        for j,(v,x) in enumerate(zip(l,r)):
            if v==x:continue
            try:
                if math.isclose(float(v),float(x),rel_tol=0.,abs_tol=1e-10):continue
            except ValueError:pass
            raise AssertionError((p,i,j,v,x))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    checks=json.loads((R/'conflicts/design.json').read_text())['sha256']
    A=D.parent/'14_advantage_check/results'
    B=D.parent/'15_time_critic_progress'
    for src in [A/'outcomes.npz',A/'metadata.csv',B/'analyze15.py',B/'results/frozen/blind_full.npz',B/'results/progress/progress_labels.csv']:
        assert sha(src)==checks[src.name],src
    assert checks['additional_progress']==sha(R/'progress16.csv')
    assert sha(R/'repeat/crossed.npz')==json.loads((R/'repeat/crossed_audit.json').read_text())['output']
    for f,n in [('progress16',5760),('repeat/crossed_manifest',720),('repeat/votes',144),('conflicts/segments',1440),('blend/scores',1440)]:
        assert len(table(R/(f+'.csv')))==1+n
    call('-m','unittest','-q','test_conflicts16','test_physics16','test_blend16','test_diagnose16')
    if args.full:
        with tempfile.TemporaryDirectory() as temp:
            t=Path(temp)
            call('conflicts16.py','--progress',R/'progress16.csv','--out',t/'conflicts','--reps','10000')
            call('blend16.py','--out',t/'blend','--reps','10000')
            call('diagnose16.py','--input',R/'repeat/crossed.npz','--out',t/'repeat','--reps','10000')
            shutil.copy(R/'progress16.csv',t/'progress16.csv')
            for fn in ['crossed.npz','p810.csv','p811.csv','p812.csv','p813.csv']:
                shutil.copy(R/'repeat'/fn,t/'repeat'/fn)
            call('physical_links16.py','--results',t)
            count=0
            for target in sorted(t.glob('*/*.csv')):
                if target.name in ['p810.csv','p811.csv','p812.csv','p813.csv']:continue
                compare(R/target.relative_to(t),target);count+=1
            print(count,'tables matched')
    print('Offline validation complete.')
if __name__=='__main__':main()
