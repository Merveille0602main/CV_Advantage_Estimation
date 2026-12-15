"""Keep all exactly reproduced scenes if a platform-specific check fails.

An incomplete panel never becomes a final CSV. Each successful 6-clip group
is cached by its input and code digest. Unverified groups must be rerun.
"""
import os
from pathlib import Path
import sys, traceback
import physics16 as p
original=p.one_scene

def isolated(job):
    path,_,cache,signature=job
    try:
        original(job)
    except Exception:
        location=cache/(signature+".failed")
        location.write_text(traceback.format_exc())
        print('unverified',path.name,'see',location,flush=True)

if __name__=='__main__':
    p.one_scene=isolated
    p.main()
