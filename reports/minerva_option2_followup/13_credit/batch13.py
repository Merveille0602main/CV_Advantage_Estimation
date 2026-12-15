"""Resumable, memory-limited simulation batches. Each process owns one simulator."""
import concurrent.futures as ft,subprocess,fcntl,os,sys,time,json,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
os.chdir(P)
def jobs(phase):
    if phase=='base':
        for offset in range(0,50,5):
            for kind in ['event','ordinary']:
                for t in (2,5,0):
                    yield t,kind,list(range(offset,offset+5)),0,8
    else:
        for q in json.loads((P/'priority.json').read_text()):
            yield q['t'],q['kind'],[q['k']],*((8,16) if phase=='extend' else (32,64))
def done(t,kind,k,lo,hi):
    d=P/'sets'/str(t)/kind/('%02d'%k)
    return (d/'info.json').exists() and all((d/f'r{r:03d}.json').exists() for r in range(lo,hi))
def missing(job):
    t,kind,ks,lo,hi=job
    return [k for k in ks if not done(t,kind,k,lo,hi)]
def worker(t,kind,ks,lo,hi):
    from six import setup,run_block,tempfile,torch
    with torch.inference_mode():
        sim=setup(t)
        try:
            sim.base._ensure_env()
            with tempfile.TemporaryDirectory(dir=P) as tmp:
                for k in ks:
                    try:run_block(sim,t,kind,k,lo,hi,Path(tmp)/'at.npz')
                    except Exception:
                        print('failed',t,kind,k,flush=True)
                        traceback.print_exc()
        finally:sim.env.close()
def avail():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
def external():
    n=0
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            cmd=f.read_bytes().split(b'\0')
            if any(a in (b'cases.py',b'attribution.py',b'base13.py',b'six.py',b'batch13.py') for a in cmd) and b'-u' in cmd:n+=1
        except OSError:pass
    return n
def go(job):
    todo=missing(job)
    if not todo:return 0
    t,kind,ks,lo,hi=job
    logfile=P/'logs'/f'pool_{t}_{kind}_{ks[0]}_{lo}.log'
    with logfile.open('a') as log:
        while True:
            with (P/'logs/start.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if avail()>3000000 and external()<=6:
                    print(time.ctime(),'start',t,kind,todo,lo,hi,avail(),flush=True)
                    p=subprocess.Popen(['bash','go.sh','batch13.py','worker',json.dumps([t,kind,todo,lo,hi])],stdout=log,stderr=log)
                    time.sleep(25)
                    break
            time.sleep(22)
        rc=p.wait()
    print(time.ctime(),'done',job,rc,'missing',missing(job),flush=True)
    return rc
def run(n):
    f=(P/'logs/batch.lock').open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for phase in ('base','extend','verify'):
        if phase=='extend':
            subprocess.run(['bash','go.sh','select13.py'],check=True)
        for j in range(2):
            remaining=[a for a in jobs(phase) if missing(a)]
            if not remaining:break
            print(time.ctime(),phase,len(remaining),'jobs',flush=True)
            with ft.ThreadPoolExecutor(n) as pool:list(pool.map(go,remaining))
        failed=[a for a in jobs(phase) if missing(a)]
        if failed:raise RuntimeError(failed)
        print('finished',phase,time.ctime(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(*json.loads(sys.argv[2]))
    else:run(int(sys.argv[1]))
