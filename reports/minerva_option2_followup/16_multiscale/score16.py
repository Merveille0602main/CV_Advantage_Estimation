"""Freeze crossed predictions. Four new suffixes plus one original control.

No outcome, progress or evaluation supervision is used. Submit only once all
four paired suffixes are available. --control-only provides a cheap preflight.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from advantage.networks import scalar_mlp
from repeat16 import read_panel, OFFSETS, key, sha

H = np.array([20, 40, 60, 100])
S15 = Path(__file__).resolve().parent.parent / "15_time_critic_progress"

def example(m, j, offset, src, extra):
    i,b=int(m['index']),int(m['frame'])
    a = src/'sets'/m['task']/m['group']/('%02d'%int(m['k']))/f'act{j}.npz'
    f = extra/f'{i:03d}_{j}.npz'
    with np.load(a) as z:
        assert int(z['b'])==b and not z['terminal'] and z['seed']==key(m)+10+j
        x,c=z['x'],z['c']
        assert x.shape==(22,8) and c.shape==(22,96)
    with np.load(f) as v:
        assert (int(v['i']), int(v['j']), int(v['b']), str(v['backend']))==(i,j,b,'EGL5090')
        assert v['origin']==sha(a) and v['seed']==key(m)+offset
        end=int(v['end'])
        assert end==0 or 20<end<=100
        assert len(v['x'])==len(v['c'])==len(v['a'])+1==(end or 100)-19
        np.testing.assert_array_equal(x[-1],v['x'][0])
        np.testing.assert_allclose(c[-1],v['c'][0],atol=2e-5,rtol=1e-5)
        x=np.concatenate([x,v['x'][1:]])
        c=np.concatenate([c,v['c'][1:]])
        info=dict(index=i,j=j,offset=offset,seed=int(v['seed']),end=end,origin=str(v['origin']),
                  suffix_sha256=sha(f),ctx_error=float(v['err']))
    ix=np.minimum(np.r_[0,H],end or 520)
    feat=np.column_stack((x[ix+1],x[ix],c[ix+1],(520-b-ix)/520))
    assert np.isfinite(feat).all()
    return feat,end or 999,info

@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    rows=read_panel(S15.parent/'14_advantage_check/results/metadata.csv')
    ids=np.array([int(m['index']) for m in rows])
    offsets=(800,) if args.control_only else (800,*OFFSETS)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    feats=[];ends=[];trace=[];ckhash={}
    for m in rows:
        for j in range(6):
            for off in offsets:
                path=args.old if off==800 else args.extra/str(off)
                a,e,desc=example(m,j,off,args.source,path)
                feats.append(a); ends.append(e); trace.append(desc)
    feat=np.stack(feats).reshape(len(ids),6,len(offsets),5,113)
    end=np.array(ends).reshape(feat.shape[:3])
    assert (feat[:,:,:,0]==feat[:,:1,:1,0]).all()
    assert (feat[:,:,:,:2]==feat[:,:,:1,:2]).all()
    values=np.full((*end.shape,3,5),np.nan)
    for task in (0,5,2):
        use=np.array([int(m['task'])==task for m in rows])
        x=feat[use].reshape(-1,113)
        for seed in range(3):
            p=args.critics/str(task)/f'success_fusion_td5_{seed}.pt'
            ckhash[f'{task}/{p.name}']=sha(p)
            ck=torch.load(p,map_location="cpu",weights_only=True)
            assert ck['n']==5 and ck['seed']==seed and ck['gamma']==1.
            net=scalar_mlp(113,ck['hidden'])
            net.load_state_dict(ck['state_dict']); net.eval()
            z=net(torch.as_tensor((x-ck['mean'])/ck['scale'],dtype=torch.float32))
            values[use,:,:,seed,:]=z.reshape(use.sum(),6,len(offsets),5).numpy()
    assert np.isfinite(values).all()
    # Invariant starting states and candidate endpoints across repeats.
    np.testing.assert_allclose(values[:,:,:, :, :2],np.broadcast_to(values[:,:,:1,:, :2],values[..., :2].shape),atol=1e-6)
    scores=np.where(end[...,None,None]<=H,1.,values[...,1:])-values[...,:1]
    frozen=S15/'results/frozen/blind_full.npz'
    with np.load(frozen) as f:
        ii=[list(f['id']).index(i) for i in ids]
        jj=[list(f['H']).index(k) for k in H]
        base=f['pred_success_5'][:,ii,:,:][:,:,:,jj].transpose(1,2,0,3)
        np.testing.assert_array_equal(f['end'][ii],end[:,:,0])
        np.testing.assert_allclose(base,scores[:,:,0],atol=1e-5,rtol=0)
        err=float(np.max(np.abs(base-scores[:,:,0])))
    if not args.control_only:
        assert len(trace)==720 and len(set(r['seed'] for r in trace))==120
    name='control' if args.control_only else 'crossed'
    dest=out/(name+'.npz')
    np.savez_compressed(dest,ids=ids,offsets=offsets,H=H,end=end,scores=scores)
    with (out/(name+'_manifest.csv')).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=trace[0]);w.writeheader();w.writerows(trace)
    log=dict(shape=list(scores.shape),axes=['scene','candidate','suffix','training_seed','steps'],
             control_max_error=err,max_ctx_error=max(r['ctx_error'] for r in trace),
             stage15=sha(frozen),output=sha(dest),checkpoints=ckhash)
    (out/(name+'_audit.json')).write_text(json.dumps(log,indent=2)+'\n')
    print('Checked',len(trace),'scores',scores.shape,'control deviation',err,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','old','critics','out','extra'):
        p.add_argument('--'+name,type=Path,required=name!='extra')
    p.add_argument('--control-only',action='store_true')
    args=p.parse_args()
    if not args.control_only and args.extra is None:p.error('provide --extra')
    run(args)
