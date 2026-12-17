"""Evaluation of missing-sample tails, curvature, and spatial contrast.
Uses the original architecture, deterministic scan split, mask, and training schedule.
Saves models and held-out predictions locally for later analysis.
"""
from .benchmark import (BASE, np, pd, plt, torch, SEED, read_all,
    mask, features, Net, evaluate, PchipInterpolator)
from scipy.signal import savgol_filter
from scipy.stats import wilcoxon
from pathlib import Path
import argparse, json, zipfile, time, traceback, shutil
import torch.nn as nn

K=100
METHODS=['Mean','Linear','PCHIP','Ridge','Ridge XY','CNN XY']
Q=[0,50,75,90,95,97.5,99,99.5,99.9,99.99]
CURV_Q=[0,50,75,90,95,99]
COLORS={'Mean':'#98a09c','Linear':'#a55b2a','PCHIP':'#c59642','Ridge':'#6789a9','Ridge XY':'#1f5a3d','CNN XY':'#35557a'}

def ridge_fit(x,y,xt,path):
    X=x.astype('d')
    xm=X.mean(0);sd=X.std(0).clip(min=1e-6);ym=y.mean(0,dtype='d')
    u=(X-xm)/sd
    mat=u.T@u
    mat.flat[::len(mat)+1]+=.001*len(u)
    b=np.linalg.solve(mat,u.T@(y-ym))
    np.savez(path,x_mean=xm,x_sd=sd,y_mean=ym,coef=b)
    def predict(z):
        p=np.empty((len(z),len(ym)),dtype='f')
        for s in range(0,len(z),2048):
            p[s:s+2048]=((z[s:s+2048]-xm)/sd)@b+ym
        return p
    return predict(x),predict(xt)

def neural_fit(x,xt,residual,device,path,epochs=12):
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
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
    net.eval()
    torch.save({'state_dict':{k:v.cpu() for k,v in net.state_dict().items()},'k':x.shape[-1],
                'output_size':residual.shape[-1],'epochs':epochs},path/'cnn_weights.pt')
    np.savez(path/'cnn_normalization.npz',mean=av,sd=sd,residual_scale=scale)
    with torch.inference_mode():
        pred=np.concatenate([net(z).cpu().numpy() for z in T.split(batch)])
    return pred*scale

def predictions(x,y,xt,a,device,path):
    d=y.shape[1];m=np.setdiff1d(np.arange(d),a);c=xt[:,4]
    def pack(z):
        p=np.empty((len(c),d),dtype='f');p[:,a]=c;p[:,m]=z
        return p
    mean=y[:,m].mean(0,dtype='d')
    np.save(path/'mean_missing.npy',mean)
    yield 'Mean',pack(np.broadcast_to(mean,(len(c),len(m))))
    hi=np.searchsorted(a,m).clip(1,len(a)-1);lo=hi-1;t=(m-a[lo])/(a[hi]-a[lo])
    yield 'Linear',pack(c[:,lo]*(1-t)+c[:,hi]*t)
    yield 'PCHIP',pack(PchipInterpolator(a,c,axis=1)(m))
    _,p=ridge_fit(features(x,False),y[:,m],features(xt,False),path/'ridge.npz')
    yield 'Ridge',pack(p)
    train,p=ridge_fit(features(x,True),y[:,m],features(xt,True),path/'ridge_spatial.npz')
    yield 'Ridge XY',pack(p)
    residual=neural_fit(x,xt,y[:,m]-train,device,path)
    yield 'CNN XY',pack(p+residual)

def edges(y,x):
    """Undirected, directly adjacent pairs of held-out test pixels, no wrap."""
    lut={(int(yy),int(xx)):i for i,(yy,xx) in enumerate(zip(y,x))}
    pairs=[(i,lut[q]) for (yy,xx),i in lut.items() for q in [(yy+1,xx),(yy,xx+1)] if q in lut]
    return np.asarray(pairs,dtype=int).reshape(-1,2)

def rms(x):return float(np.sqrt(np.mean(np.square(x,dtype='d'),dtype='d')))
def tails(err):
    # exactly ceil(N*(1-q/100)) largest missing-point errors, including ties naturally.
    flat=np.sort(err.ravel())
    n=len(flat)
    cs=np.cumsum(flat[::-1],dtype='d')
    rows=[]
    for q in Q:
        count=max(1,int(np.ceil(n*(100-q)/100-1e-9)))
        rows.append(dict(quantile=q,tail_fraction_pct=100-q,count=count,
                         tail_mae_pN=float(cs[count-1]/count*1000),threshold_pN=float(flat[n-count]*1000)))
    return rows

def assess(ref,pred,hidden,curve,thresholds,pairs,turn):
    diff=pred[:,hidden].astype('d')-ref[:,hidden]
    err=np.abs(diff)
    result=evaluate(ref,pred,np.setdiff1d(np.arange(ref.shape[1]),hidden),turn)
    result['hidden_mae_pN']=float(err.mean()*1000)
    # Remove scan-level phase-locked common waveform from both prediction and reference.
    r=ref[:,hidden].astype('d');r-=r.mean(0)
    p=pred[:,hidden].astype('d');p-=p.mean(0)
    result['spatial_centered_rmse_pN']=1000*rms(p-r)
    result['spatial_centered_relative_pct']=100*rms(p-r)/max(rms(r),1e-12)
    # Test actual differences between directly adjacent pairs of held-out pixels.
    i,j=pairs.T
    rdiff=ref[i][:,hidden].astype('d')-ref[j][:,hidden]
    pdiff=pred[i][:,hidden].astype('d')-pred[j][:,hidden]
    result['neighbor_contrast_rmse_pN']=1000*rms(pdiff-rdiff)
    result['neighbor_contrast_relative_pct']=100*rms(pdiff-rdiff)/max(rms(rdiff),1e-12)
    result['neighbor_pairs']=len(pairs)
    # Relative map MAE: each metric normalized by mean absolute reference feature in that scan.
    for name,r0,p0 in [('min',ref[:,turn:].min(1),pred[:,turn:].min(1)),
                       ('max',ref[:,:turn].max(1),pred[:,:turn].max(1)),
                       ('mean',ref.mean(1,dtype='d'),pred.mean(1,dtype='d'))]:
        result[name+'_mae_pN']=float(np.abs(r0-p0).mean()*1000)
        result[name+'_normalized_mae_pct']=float(100*np.abs(r0-p0).mean()/max(np.abs(r0).mean(),1e-12))
    curvature=[]
    for q,threshold in zip(CURV_Q,thresholds):
        subset=curve>=threshold
        e=err[subset]
        curvature.append(dict(quantile=q,threshold_nN_per_index2=float(threshold),
                              positions=int(subset.sum()),mae_pN=float(e.mean()*1000),rmse_pN=1000*rms(e)))
    return result,tails(err),curvature

def run(out,device):
    scans=read_all(out,8192)
    assert [r['tag'] for r in scans]==[f'S{i:02}' for i in range(3,10)]
    assert shutil.disk_usage(out).free>2_500_000_000,'Need at least 2.5 GB free disk for saved predictions'
    allrows=[];tailrows=[];curverows=[]
    for hold,test in enumerate(scans):
        tag=test['tag']; print('Holdout',tag,flush=True)
        path=out/'saved_folds'/tag;path.mkdir(parents=True,exist_ok=True)
        ref=test['patch'][:,4];a,m=mask(ref.shape[-1],K)
        rng=np.random.default_rng(SEED+hold)
        tr=[r['patch'][rng.choice(len(r['patch']),min(len(r['patch']),4096),replace=False)] for j,r in enumerate(scans) if j!=hold]
        x=np.concatenate([p[:,:,a] for p in tr]);y=np.concatenate([p[:,4] for p in tr]);del tr
        xt=np.ascontiguousarray(test['patch'][:,:,a])
        np.savez(path/'heldout.npz',reference_nN=ref,sparse_patch_nN=xt,observed_indices=a,hidden_indices=m,y=test['y'],x=test['x'],turn=test['meta']['turn'])
        (path/'split.json').write_text(json.dumps({'heldout':tag,'training':[r['tag'] for j,r in enumerate(scans) if j!=hold],'seed':SEED,'epochs':12,
            'train_per_scan':4096,'test_pixels':len(ref),'points':K,'model_source':'afm_reconstruction/benchmark.py'},indent=2),encoding='utf-8')
        # Smoothed second derivative of actual complete curves, used for evaluation ONLY.
        # 11-point degree-3 Savitzky-Golay derivative, same fixed mask for every method.
        curvature=np.abs(savgol_filter(ref,11,3,deriv=2,axis=-1,mode='interp')[:,m])
        thresholds=np.percentile(curvature,CURV_Q)
        adj=edges(test['y'],test['x'])
        if len(adj)==0:raise ValueError('No adjacent pairs')
        for name,pred in predictions(x,y,xt,a,device,path):
            np.save(path/(name.replace(' ','_')+'_prediction_nN.npy'),pred)
            stats,tail,curv=assess(ref,pred,m,curvature,thresholds,adj,test['meta']['turn'])
            key=dict(scan=tag,method=name,points=K)
            allrows.append(dict(**key,**stats))
            tailrows.extend(dict(**key,**r) for r in tail)
            curverows.extend(dict(**key,**r) for r in curv)
            print(name,'relative',round(stats['relative_error_pct'],3),'tail 99%',round(tail[-4]['tail_mae_pN'],1),'adjacent',round(stats['neighbor_contrast_relative_pct'],2),flush=True)
        for file,rows in [('scores.csv',allrows),('point_tails.csv',tailrows),('curvature.csv',curverows)]:
            pd.DataFrame(rows).to_csv(out/file,index=False)
        del x,y,xt,curvature
    return pd.DataFrame(allrows),pd.DataFrame(tailrows),pd.DataFrame(curverows)

def summary_pair(data,metric,label,rows):
    piv=data.pivot(index='scan',columns='method',values=metric)
    for baseline in ['Linear','PCHIP']:
        for method in ['Ridge','Ridge XY','CNN XY']:
            a=piv[baseline];b=piv[method];pct=100*(a-b)/a
            # Exploratory paired test; scans are not assumed independent specimens.
            diff=a-b
            p=float(wilcoxon(diff,alternative='two-sided',method='exact').pvalue) if np.all(diff!=0) else None
            rows.append(dict(metric=label,baseline=baseline,method=method,baseline_median=a.median(),model_median=b.median(),
                             median_paired_improvement_pct=pct.median(),min_improvement_pct=pct.min(),max_improvement_pct=pct.max(),
                             wins=int((b<a).sum()),ties=int((b==a).sum()),scans=len(piv),exploratory_wilcoxon_p=p))
            for scan in piv.index:
                yield dict(metric=label,baseline=baseline,method=method,scan=scan,baseline_value=a.loc[scan],model_value=b.loc[scan],improvement_pct=pct.loc[scan])

def report(out,df,tail,curv):
    df.groupby('method').median(numeric_only=True).reset_index().to_csv(out/'medians.csv',index=False)
    tail.groupby(['method','quantile']).median(numeric_only=True).reset_index().to_csv(out/'tail_medians.csv',index=False)
    curv.groupby(['method','quantile']).median(numeric_only=True).reset_index().to_csv(out/'curvature_medians.csv',index=False)
    rows=[];pairs=[]
    for metric in ['relative_error_pct','hidden_mae_pN','hidden_rmse_pN','spatial_centered_relative_pct','neighbor_contrast_relative_pct',
                   'min_normalized_mae_pct','max_normalized_mae_pct','mean_normalized_mae_pct']:
        pairs.extend(summary_pair(df,metric,metric,rows))
    for q in [90,95,99,99.9,99.99]:
        pairs.extend(summary_pair(tail[tail['quantile']==q],'tail_mae_pN',f'worst_tail_q{q}_mae_pN',rows))
    for q in [90,95,99]:
        pairs.extend(summary_pair(curv[curv['quantile']==q],'mae_pN',f'curvature_q{q}_mae_pN',rows))
    pd.DataFrame(rows).to_csv(out/'paired_summary.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_scans.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for name in METHODS:
        gg=tail[tail.method==name].groupby('tail_fraction_pct').tail_mae_pN.median().sort_index()
        ax[0].plot(gg.index,gg,'-o',label=name,c=COLORS[name],ms=4)
        g=curv[curv.method==name].groupby('quantile').mae_pN.median()
        ax[1].plot(100-g.index,g,'-o',label=name,c=COLORS[name],ms=4)
    for a in ax:
        a.set(xscale='log',yscale='log',ylabel='Mean absolute force error (pN)')
        a.invert_xaxis();a.grid(alpha=.22);a.legend(fontsize=8)
    ax[0].set(xlabel='Worst-error tail (% of missing points)',title='Pointwise error tails')
    ax[1].set(xlabel='Highest curvature (% of missing points)',title='Reference high-curvature regions')
    fig.suptitle(f'{K} / 612 force samples • medians of seven held-out scans')
    fig.savefig(out/'tails_and_curvature.png',dpi=180);plt.close(fig)
    # Explicit paired improvement on each scan, versus interpolation.
    pp=pd.DataFrame(pairs)
    metrics=['relative_error_pct','worst_tail_q99_mae_pN','curvature_q95_mae_pN','neighbor_contrast_relative_pct']
    labels=['Whole-curve relative error','Worst 1% missing points','Highest 5% curvature','Neighbour contrast']
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,metric,title in zip(axes.flat,metrics,labels):
        z=pp[(pp.metric==metric)&(pp.baseline=='PCHIP')&pp.method.isin(['Ridge XY','CNN XY'])]
        for name,offset in [('Ridge XY',-.1),('CNN XY',.1)]:
            x=z[z.method==name].sort_values('scan')
            ax.scatter(np.arange(len(x))+offset,x.improvement_pct,label=name,c=COLORS[name],s=45)
        ax.axhline(0,color='#444',lw=1,ls='--');ax.set_xticks(np.arange(len(x)),x.scan)
        ax.set(title=title,ylabel='Error reduction vs PCHIP (%)');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'paired_improvements.png',dpi=180);plt.close(fig)
    (out/'method_notes.txt').write_text(
        f'All methods use exactly {K} fixed indices per 612-point curve. Six training scans, one held-out scan, seven folds; 8192 deterministic random interior test pixels in each fold. All pointwise errors exclude measured positions. Tail uses each method’s own ranked absolute errors within each scan; a tail fraction selects exactly the worst ceil(N*fraction) points. Curvature uses reference-only absolute Savitzky–Golay second derivative (11-point window, degree 3) and identical positions for every method. Spatial contrast uses adjacent pairs among sampled held-out pixels. Relative spatial centered error removes phase mean separately from reference and reconstruction. Feature normalized MAE divides by mean absolute reference feature, per scan. Summaries equally weight scans. Paired tests exploratory: same scans previously used for method selection, scans may not be independent specimens; no pixel-level significance claims. All artifacts under saved_folds contain predictions/weights for these sampled test pixels, not full maps.',encoding='utf-8')

def main():
    global K
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--points',type=int,choices=(100,25),required=True)
    args=parser.parse_args();K=args.points
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);start=time.time()
    try:
        device='cuda' if torch.cuda.is_available() else 'cpu'
        df,tail,curv=run(out,device);report(out,df,tail,curv)
        s=dict(status='OK',scans=7,points=K,rows=len(df),device=device,elapsed_seconds=time.time()-start,
               saved_fold_bytes=sum(p.stat().st_size for p in (out/'saved_folds').rglob('*') if p.is_file()))
    except Exception as e:
        s=dict(status='ERROR',error=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.time()-start);print(s['traceback'],flush=True)
    (out/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    with zipfile.ZipFile(out/'AFM-precision-followup.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.is_file() and p.suffix in ('.csv','.png','.json','.txt'):z.write(p,p.name)
    print(s,flush=True);return 0 if s['status']=='OK' else 1
if __name__=='__main__':raise SystemExit(main())
