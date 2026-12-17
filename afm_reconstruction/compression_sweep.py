"""Dense uniform sampling sweep and physical feature maps; same held-out scan protocol."""
from .benchmark import (BASE, load, NHFFile, np, pd, plt, torch, SEED, read_all,
    mask, run, report, ridge, features)
from .full_field import choose_inputs, sparse_patches
from pathlib import Path
import matplotlib
import argparse, json, zipfile, time, traceback

# Predeclared points: cover 50%-98% removal broadly, with one percent steps
# around the crossover. Retain the five original budgets for exact comparisons.
REMOVALS=[50,60,65,70,72,74,76,*range(78,92),93,94,97,98]
BUDGETS=sorted(set([round(612*(1-p/100)) for p in REMOVALS]+[200,100,50,25,10]),reverse=True)

def analyze(df,out):
    d=df.pivot(index=['points','scan'],columns='method',values='relative_error_pct')
    pair=d[['Ridge XY','CNN XY']].copy()
    pair['cnn_minus_ridge_pp']=pair['CNN XY']-pair['Ridge XY']
    pair['cnn_over_ridge']=pair['CNN XY']/pair['Ridge XY']
    pair=pair.reset_index()
    pair['removed_pct']=100*(1-pair.points/612)
    pair.to_csv(out/'paired.csv',index=False)
    summary=[]
    for k,g in pair.groupby('points'):
        all_methods=d.loc[k]
        row=dict(points=k,removed_pct=100*(1-k/612),ridge_median=g['Ridge XY'].median(),cnn_median=g['CNN XY'].median(),
          median_paired_delta_pp=g.cnn_minus_ridge_pp.median(),min_paired_delta_pp=g.cnn_minus_ridge_pp.min(),
          max_paired_delta_pp=g.cnn_minus_ridge_pp.max(),q25_paired_delta_pp=g.cnn_minus_ridge_pp.quantile(.25),
          q75_paired_delta_pp=g.cnn_minus_ridge_pp.quantile(.75),ridge_wins=int((g.cnn_minus_ridge_pp>0).sum()),
          cnn_wins=int((g.cnn_minus_ridge_pp<0).sum()),ties=int((g.cnn_minus_ridge_pp==0).sum()),
          median_best=all_methods.median().idxmin())
        summary.append(row)
    s=pd.DataFrame(summary).sort_values('removed_pct')
    s.to_csv(out/'crossover.csv',index=False)
    fig,ax=plt.subplots(2,1,figsize=(10,8),sharex=True,layout='constrained')
    styles={'Mean':('#929c96','--'),'Linear':('#a55b2a','-'),'PCHIP':('#a55b2a','--'),
            'Ridge':('#557aa2','--'),'Ridge XY':('#1f5a3d','-'),'CNN XY':('#35557a','-')}
    for name in styles:
        gg=df[df.method==name].groupby('removed_pct').relative_error_pct
        med=gg.median().sort_index()
        col,ls=styles[name]
        ax[0].plot(med.index,med,color=col,ls=ls,marker='o',ms=3,label=name)
    ax[0].set(yscale='log',ylabel='Relative RMS force error (%)')
    ax[0].legend(ncol=3,fontsize=9)
    for scan,g in pair.groupby('scan'):
        g=g.sort_values('removed_pct')
        ax[1].plot(g.removed_pct,g.cnn_minus_ridge_pp,c='#a2aaa4',alpha=.6,lw=.8)
    ax[1].fill_between(s.removed_pct,s.q25_paired_delta_pp,s.q75_paired_delta_pp,color='#35557a',alpha=.18,label='Middle 50% of scans')
    ax[1].plot(s.removed_pct,s.median_paired_delta_pp,color='#35557a',marker='o',ms=3,label='Median paired difference')
    ax[1].axhline(0,color='#202a25',lw=1,ls='--')
    ax[1].set(xlabel='Force samples removed (%)',ylabel='CNN minus spatial ridge (percentage points)')
    ax[1].legend(fontsize=9)
    for a in ax:
        a.axvline(100*(1-100/612),color='#1f5a3d',ls=':',lw=1.5)
        a.grid(alpha=.2)
    fig.suptitle('Dense compression sweep • seven held-out scans')
    fig.savefig(out/'dense_sweep.png',dpi=180);plt.close(fig)
    # A zoom emphasizing the actual crossover; no line interpolation treated as evidence.
    fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
    z=s[(s.removed_pct>=70)&(s.removed_pct<=92.1)]
    for name,color in [('Ridge XY','#1f5a3d'),('CNN XY','#35557a')]:
        gg=df[(df.method==name)&(df.removed_pct>=70)&(df.removed_pct<=92.1)].groupby('removed_pct').relative_error_pct
        ax[0].plot(gg.median().index,gg.median(),'-o',label=name,c=color,ms=4)
    ax[0].set(ylabel='Median relative error (%)');ax[0].legend()
    ax[1].fill_between(z.removed_pct,z.min_paired_delta_pp,z.max_paired_delta_pp,color='#b5cabd',alpha=.35,label='Min–max of 7 scans')
    ax[1].plot(z.removed_pct,z.median_paired_delta_pp,'-o',color='#35557a',ms=4,label='Median paired difference')
    ax[1].axhline(0,color='black',ls='--',lw=1);ax[1].set(xlabel='Force samples removed (%)',ylabel='CNN minus spatial ridge (pp)')
    ax[1].legend()
    for a in ax:a.grid(alpha=.2)
    fig.savefig(out/'crossover_zoom.png',dpi=180);plt.close(fig)

METRICS=['Retraction minimum','Approach maximum','Cycle mean']
def properties(a,turn,indices=None):
    if indices is None: return [a[...,turn:].min(-1),a[...,:turn].max(-1),a.mean(-1,dtype='d')]
    return [a[...,indices>=turn].min(-1),a[...,indices<turn].max(-1),a.mean(-1,dtype='d')]

def render_maps(ref,raw,recon,tag,out):
    fig,axes=plt.subplots(3,4,figsize=(12,9.0),layout='constrained')
    for i,metric in enumerate(METRICS):
        lo,hi=np.percentile(ref[i],[1,99])
        err=np.abs(recon[i]-ref[i]); err_raw=np.abs(raw[i]-ref[i])
        vmax=max(float(np.percentile(err,99)),float(np.percentile(err_raw,99)),1e-8)
        for j,(label,ar) in enumerate(zip(['Reference','Degraded','Spatial ridge','Reconstruction error'],[ref[i],raw[i],recon[i],err])):
            ax=axes[i,j]
            if j<3:
                im=ax.imshow(ar,origin='lower',cmap='viridis',vmin=lo,vmax=hi,interpolation='nearest')
            else:
                er=ax.imshow(ar,origin='lower',cmap='magma',vmin=0,vmax=vmax,interpolation='nearest')
            if i==0:ax.set_title(label,fontsize=10)
            ax.set_xticks([]);ax.set_yticks([])
            if j==0:ax.set_ylabel(metric+' (nN)',fontsize=10)
            if j in (1,2):
                e=err_raw if j==1 else err
                ax.set_xlabel(f'MAE {1000*e.mean():.1f} pN',fontsize=10)
            if tag=='S03':
                # Direct image assets for the Manim video. Row scale matches grid.
                plt.imsave(out/f'S03_feature_{i}_{j}.png',ar,origin='lower',cmap='viridis' if j<3 else 'magma',
                           vmin=lo if j<3 else 0,vmax=hi if j<3 else vmax)
        fig.colorbar(im,ax=list(axes[i,:3]),label='Force (nN)',shrink=.8,extend='both')
        fig.colorbar(er,ax=axes[i,3],label='Absolute error (nN)',shrink=.8,extend='max')
        if tag=='S03':
            scales.append(dict(metric=metric,lo=float(lo),hi=float(hi),error_max=vmax))
    fig.suptitle(f'{tag} | 100 of 612 points | physical force maps',fontsize=14)
    fig.savefig(out/(tag+'_features.png'),dpi=135);plt.close(fig)

scales=[]
def map_run(scans,out):
    names=pd.read_csv(out/'inputs.csv').query("status=='OK'").set_index('scan_id').file.to_dict()
    files=sorted(p for p in (BASE/'data').rglob('*') if p.is_file() and p.suffix.lower()=='.nhf')
    rows=[]
    for hold,test in enumerate(scans):
        tag=test['tag']; print('Physical map benchmark',tag,flush=True)
        a,x,y=choose_inputs(scans,hold)
        with NHFFile(next(p for p in files if p.name==names[tag])) as f:
            j=int(tag.split('.')[1])-1 if '.' in tag else 0
            v,meta=load(list(f.measurements.values())[j])
        h,w,d=v.shape
        xt,sparse=sparse_patches(v,a)
        missing=np.setdiff1d(np.arange(d),a)
        _,pr=ridge(features(x,True),y[:,missing],features(xt,True))
        pred=np.empty((h*w,d),dtype='f')
        pred[:,a]=xt[:,4];pred[:,missing]=pr
        assert np.array_equal(pred[:,a],xt[:,4])
        del pr,xt,x,y
        pred=pred.reshape(h,w,d)
        ref=properties(v,meta['turn'])
        raw=properties(sparse,meta['turn'],a)
        rec=properties(pred,meta['turn'])
        del v,pred,sparse
        render_maps(ref,raw,rec,tag,out)
        for i,k in enumerate(METRICS):
            for method,m in [('Degraded',raw[i]),('Ridge XY',rec[i])]:
                err=np.abs(m-ref[i])*1000
                rows.append(dict(scan=tag,metric=k,method=method,points=100,full_points=d,pixels=h*w,mae_pN=float(err.mean()),
                                 p95_pN=float(np.percentile(err,95)),map_r=float(np.corrcoef(m.ravel(),ref[i].ravel())[0,1])))
        pd.DataFrame(rows).to_csv(out/'feature_scores.csv',index=False)
    (out/'map_scales.json').write_text(json.dumps(scales,indent=2),encoding='utf-8')
    pd.DataFrame(rows).groupby(['metric','method'])[['mae_pN','p95_pN','map_r']].median().reset_index().to_csv(out/'feature_medians.csv',index=False)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    t=time.time()
    try:
        device='cuda' if torch.cuda.is_available() else 'cpu'
        print('Device:',device,'Budgets:',BUDGETS,flush=True)
        scans=read_all(out,8192)
        assert [x['tag'] for x in scans]==[f'S{i:02}' for i in range(3,10)]
        map_run(scans,out)
        print('Physical comparisons complete. Starting dense compression sweep.',flush=True)
        df=run(scans,out,device,12,BUDGETS)
        report(out,df,device,12);analyze(df,out)
        s=dict(status='OK',scans=len(scans),budgets=BUDGETS,rows=len(df),device=device,elapsed_seconds=time.time()-t)
    except Exception as e:
        s=dict(status='ERROR',error=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.time()-t)
        print(s['traceback'],flush=True)
    (out/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    with zipfile.ZipFile(out/'AFM-dense-followup.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.is_file() and p.suffix in ('.csv','.png','.html','.json'):z.write(p,p.name)
    print(s,flush=True)
    return 0 if s["status"]=="OK" else 1
if __name__=='__main__':raise SystemExit(main())
