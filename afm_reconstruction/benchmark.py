"""Uniform force-curve super-resolution: leave-one-scan-out, fixed masks."""
from .data import BASE, load, digest, NHFFile, np, pd, plt
from scipy.interpolate import PchipInterpolator
from pathlib import Path
import argparse, json, time, zipfile, traceback
import torch
from torch import nn
import torch.nn.functional as F

SEED=114
METHODS=['Mean','Linear','PCHIP','Ridge','Ridge XY','CNN XY']
torch.set_num_threads(3)

def gather(v,n=8192,seed=SEED):
    h,w,d=v.shape
    rng=np.random.default_rng(seed)
    ids=np.sort(rng.choice((h-2)*(w-2),min(n,(h-2)*(w-2)),replace=False))
    y=ids//(w-2)+1
    x=ids%(w-2)+1
    # Patch ordering is y, x then time. The central curve is entry four.
    return np.stack([v[y+i,x+j] for i in (-1,0,1) for j in (-1,0,1)],axis=1),y,x

def read_all(out,n):
    files=sorted(p for p in (BASE/'data').rglob('*') if p.is_file() and p.suffix.lower()=='.nhf')
    scans=[];status=[];seen=set()
    for i,p in enumerate(files,1):
        tag=f'S{i:02}'
        row=dict(scan_id=tag,file=p.name)
        try:
            sha=digest(p)
            if sha in seen:
                status.append(dict(row,status='Duplicate'))
                continue
            seen.add(sha)
            with NHFFile(p) as f:
                for j,m in enumerate(f.measurements.values(),1):
                    name=tag if len(f.measurements)==1 else f'{tag}.{j}'
                    v,meta=load(m)
                    try:
                        if (meta['samples'],meta['turn'],round(meta['drive_Hz']))!=(612,306,4900):
                            status.append(dict(row,**meta,status='Different acquisition setting; excluded'))
                            continue
                        q,y,x=gather(v,n,SEED+i)
                        scans.append(dict(tag=name,patch=q,y=y,x=x,meta=meta))
                        status.append(dict(file=p.name,scan_id=name,status='OK',**meta))
                        print('Read',name,len(q),p.name,flush=True)
                    finally: del v
        except Exception as e:
            status.append(dict(row,status='ERROR: '+str(e)[:200]))
            print('Read error',tag,e,flush=True)
    pd.DataFrame(status).to_csv(out/'inputs.csv',index=False)
    if len(scans)<2: raise ValueError('Need at least two compatible scans')
    return scans

def mask(d,k):
    # Equally spaced in cycle index, rounded to the closest recorded sample.
    a=np.rint(np.linspace(0,d-1,k)).astype(int)
    assert len(np.unique(a))==k
    return a,np.setdiff1d(np.arange(d),a)

def ridge(x,y,xt):
    X=x.astype('d')
    xm=X.mean(0)
    sd=X.std(0).clip(min=1e-6)
    ym=y.mean(0,dtype='d')
    u=(X-xm)/sd
    mat=u.T@u
    mat.flat[::len(mat)+1]+=.001*len(u)
    b=np.linalg.solve(mat,u.T@(y-ym))
    # Chunk the prediction to limit memory.
    def predict(z):
        p=np.empty((len(z),len(ym)),dtype='f')
        for s in range(0,len(z),2048):
            p[s:s+2048]=((z[s:s+2048]-xm)/sd)@b+ym
        return p
    return predict(x),predict(xt)

def features(q,spatial):
    c=q[:,4]
    if not spatial:return c
    return np.concatenate([c,q[:,[1,3,5,7]].mean(1)],axis=1)

class Net(nn.Module):
    def __init__(self,k,m):
        super().__init__()
        self.local=nn.Sequential(nn.Conv3d(1,12,(3,3,5),padding=(0,0,2)),nn.SiLU())
        self.temporal=nn.Sequential(nn.Conv1d(12,24,5,padding=2),nn.SiLU(),
            nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(384,128),nn.SiLU(),nn.Linear(128,m))
        nn.init.zeros_(self.temporal[-1].weight)
        nn.init.zeros_(self.temporal[-1].bias)
    def forward(self,x):
        return self.temporal(self.local(x.reshape(-1,1,3,3,x.shape[-1])).flatten(2))

def neural(x,xt,residual,device,epochs=12):
    # Training-only normalization. Loss sees the in-training missing values.
    torch.manual_seed(SEED)
    av=x[:,4].mean(0,dtype='d').astype('f')
    sd=x[:,4].std(0,dtype='d').clip(min=.01).astype('f')
    scale=np.sqrt(np.mean(residual**2,axis=0,dtype='d')).clip(min=.02).astype('f')
    X=torch.from_numpy(np.ascontiguousarray((x-av)/sd)).to(device)
    Y=torch.from_numpy(np.ascontiguousarray(residual/scale)).to(device)
    T=torch.from_numpy(np.ascontiguousarray((xt-av)/sd)).to(device)
    net=Net(x.shape[-1],residual.shape[-1]).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    batch=256
    rng=np.random.default_rng(SEED)
    for epoch in range(epochs):
        net.train()
        order=rng.permutation(len(X))
        opt.param_groups[0]['lr']=.00015+.00185*.5*(1+np.cos(np.pi*epoch/max(1,epochs-1)))
        for start in range(0,len(order),batch):
            sel=torch.as_tensor(order[start:start+batch],device=device)
            loss=(net(X[sel])-Y[sel]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
    net.eval()
    with torch.inference_mode():
        pred=np.concatenate([net(z).cpu().numpy() for z in T.split(batch)])
    return pred*scale

def predictions(x,y,xt,a,device,epochs):
    # x, xt: sparse patch samples only. y: complete center curves from training scans.
    d=y.shape[1];m=np.setdiff1d(np.arange(d),a)
    c=xt[:,4]
    def pack(z):
        p=np.empty((len(c),d),dtype='f')
        p[:,a]=c
        p[:,m]=z
        return p
    yield 'Mean',pack(np.broadcast_to(y[:,m].mean(0,dtype='d'),(len(c),len(m))))
    hi=np.searchsorted(a,m).clip(1,len(a)-1);lo=hi-1
    t=(m-a[lo])/(a[hi]-a[lo])
    yield 'Linear',pack(c[:,lo]*(1-t)+c[:,hi]*t)
    yield 'PCHIP',pack(PchipInterpolator(a,c,axis=1)(m))
    _,p=ridge(features(x,False),y[:,m],features(xt,False))
    yield 'Ridge',pack(p)
    train,p=ridge(features(x,True),y[:,m],features(xt,True))
    yield 'Ridge XY',pack(p)
    residual=neural(x,xt,y[:,m]-train,device,epochs)
    yield 'CNN XY',pack(p+residual)

def evaluate(ref,pred,a,turn):
    assert np.array_equal(ref[:,a],pred[:,a]),'measured values changed'
    delta=np.subtract(ref,pred,dtype='d'); sse=np.einsum('ij,ij->',delta,delta)
    m=np.setdiff1d(np.arange(ref.shape[1]),a)
    energy=np.einsum('ij,ij->',ref,ref,dtype='d')
    minima=ref[:,turn:].min(1);mhat=pred[:,turn:].min(1)
    peak=ref[:,:turn].max(1);phat=pred[:,:turn].max(1)
    def corr(x,y):
        return np.corrcoef(x,y)[0,1] if min(np.ptp(x),np.ptp(y))>0 else np.nan
    centered=ref.astype('d')-ref.mean(0,dtype='d')
    residual_energy=np.einsum('ij,ij->',centered,centered)
    return dict(relative_error_pct=100*np.sqrt(sse/energy),
        variability_error_pct=100*np.sqrt(sse/residual_energy) if residual_energy>0 else np.nan,
        hidden_rmse_pN=1000*np.sqrt(sse/(len(ref)*len(m))),
        minimum_mae_pN=1000*np.abs(minima-mhat).mean(dtype='d'),
        minimum_p95_pN=1000*np.percentile(np.abs(minima-mhat),95),
        minimum_map_r=corr(minima,mhat),
        approach_peak_mae_pN=1000*np.abs(peak-phat).mean(dtype='d'))

def run(scans,out,device,epochs,budgets,train_count=4096):
    rows=[]; examples=[]
    for hold,test in enumerate(scans):
        d=test['patch'].shape[-1]
        # Random, balanced subsamples from each training scan; held-out scan never enters training.
        rng=np.random.default_rng(SEED+hold)
        tr=[r['patch'][rng.choice(len(r['patch']),min(len(r['patch']),train_count),replace=False)]
            for j,r in enumerate(scans) if j!=hold]
        ref=test['patch'][:,4]
        y=np.concatenate([p[:,4] for p in tr])
        for k in budgets:
            if k>=d:continue
            a,_=mask(d,k)
            x=np.concatenate([p[:,:,a] for p in tr])
            xt=np.ascontiguousarray(test['patch'][:,:,a])
            print(test['tag'],k,'shared points;',len(y),'training curves;',len(ref),'test curves',flush=True)
            for name,pred in predictions(x,y,xt,a,device,epochs):
                stats=evaluate(ref,pred,a,test['meta']['turn'])
                rows.append(dict(scan=test['tag'],method=name,points=k,full_points=d,
                    compression=d/k,removed_pct=100*(1-k/d),test_pixels=len(ref),
                    train_pixels=len(y),training_scans=','.join(r['tag'] for j,r in enumerate(scans) if j!=hold),**stats))
                print(f"  {name:9s} {stats['relative_error_pct']:6.2f}%  min MAE {stats['minimum_mae_pN']:7.1f} pN",flush=True)
                if k in (100,25):
                    for i in (0,len(ref)//2):
                        examples.append(pd.DataFrame(dict(scan=test['tag'],points=k,method=name,
                            pixel=i,y=test['y'][i],x=test['x'][i],cycle=np.arange(d),
                            observed=np.isin(np.arange(d),a),reference_nN=ref[i],prediction_nN=pred[i])))
            pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
            del x,xt
        del y,tr
    if examples:pd.concat(examples,ignore_index=True).to_csv(out/'examples.csv',index=False)
    return pd.DataFrame(rows)

def report(out,df,device,epochs):
    metrics=['relative_error_pct','variability_error_pct','hidden_rmse_pN','minimum_mae_pN','minimum_p95_pN','minimum_map_r','approach_peak_mae_pN']
    med=df.groupby(['points','method'],sort=False)[['compression']+metrics].median().reset_index()
    med.to_csv(out/'medians.csv',index=False)
    colors=['#82939c','#a55b2a','#ca8a13','#5474a0','#468e99','#00786d']
    fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for axis,metric,label in zip(ax,['relative_error_pct','minimum_mae_pN'],['Whole-curve relative error (%)','Retraction minimum MAE (pN)']):
        for name,color in zip(METHODS,colors):
            s=med[med.method==name].sort_values('compression')
            axis.plot(s.compression,s[metric],'-o',label=name,c=color,ms=4)
        axis.set(xscale='log',yscale='log',xlabel='Force samples compression',ylabel=label)
        axis.grid(alpha=.22)
    ax[0].legend(fontsize=9)
    fig.suptitle('Uniform sampling — held-out scans (median scores)',weight='bold')
    fig.savefig(out/'compression.png',dpi=180);plt.close(fig)
    page='''<!doctype html><meta charset="utf-8"><title>Uniform force curve reconstruction</title>
<style>body{font:16px/1.5 system-ui;color:#172f43;max-width:1120px;padding:3%;margin:auto}img{width:100%}td,th{padding:7px;border-bottom:1px solid #dfe7ed;text-align:right}div{overflow:auto}</style>
<h1>Uniform force-curve reconstruction</h1>
<p>For each compatible scan, train on the other scans. All XY pixels use identical rounded, equally spaced cycle indices including the endpoints. Every method copies the measured values exactly. Interpolation does not require training. Ridge and CNN use only the training scans as supervision. CNN is a residual network using a 3 × 3 spatial patch and temporal convolutions. Reported scores are from a deterministic random sample of interior pixels in each held-out scan, with the same pixels across methods and budgets.</p>
<p>The benchmark simulates reduced point density at the original 4.9 kHz actuation. It does not validate performance at higher physical actuation rates or independent specimens. Relative error is RMS error divided by reference RMS force. Variability error divides by RMS spatial variation around the reference cycle mean. Retraction minimum and approach peak are force extrema, not calibrated modulus or a full adhesion model.</p>
<img src="compression.png" alt="Compression curves"><h2>Median scores across scans</h2>'''
    page+='<div>'+med.to_html(index=False,float_format=lambda x:f'{x:.3f}')+'</div>'
    page+='<h2>Scores per held-out scan</h2><div>'+df.to_html(index=False,float_format=lambda x:f'{x:.3f}')+'</div>'
    page+=f'<p>PyTorch {torch.__version__}; device {device}; {epochs} training epochs.</p>'
    (out/'report.html').write_text(page,encoding='utf-8')
