"""Hash and atomically store trajectory arrays."""
import numpy as np,hashlib
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def save(path,**d):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**d)
    tmp.replace(path)
