from pathlib import Path
import os,sys,json,time,hashlib,fcntl,tempfile
import numpy as np
P=Path(__file__).resolve().parent
D=P.parent/'12_difficulty_survey'
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(d,indent=1,allow_nan=False))
    q.replace(p)
def native_setup():
    import native
    native.P=P
    return native
def microwave(k,count):
    import protocol,replay12
    native_setup()
    protocol.P=P
    replay12.P=P
    replay12.run('train',2,k,count,1)
if __name__=='__main__':microwave(int(sys.argv[1]),int(sys.argv[2]))
