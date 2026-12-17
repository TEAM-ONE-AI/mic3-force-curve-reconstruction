"""Full field verification with the previously benchmarked fixed 100-point mask."""
from .benchmark import (BASE, load, NHFFile, np, pd, plt, torch, 
    SEED, read_all, mask, predictions, evaluate)
from pathlib import Path
import argparse, json, zipfile, time, traceback
import shutil

def sparse_patches(V,a):
    h,w,d=V.shape
    sparse=np.ascontiguousarray(V[:,:,a])
    p=np.pad(sparse,((1,1),(1,1),(0,0)),mode='edge')
    # Nine aligned sparsely sampled curves, even at borders.
    patch=np.empty((h,w,9,len(a)),dtype='f')
    for j,(dy,dx) in enumerate((i,j) for i in range(3) for j in range(3)):
        patch[:,:,j]=p[dy:dy+h,dx:dx+w]
    return patch.reshape(h*w,9,len(a)),sparse

def maps_figure(maps,tag,out):
    labels=['Reference','PCHIP','Ridge XY','CNN XY']
    fig,axes=plt.subplots(2,4,figsize=(13,7.3),layout='constrained')
    lo,hi=np.percentile(maps['Reference'],[1,99])
    scale=max(np.percentile(abs(maps[k]-maps['Reference']),99) for k in labels[1:])
    for name,ax,err_ax in zip(labels,axes[0],axes[1]):
        im=ax.imshow(maps[name],origin='lower',cmap='viridis',vmin=lo,vmax=hi,interpolation='nearest')
        ax.set_title(name)
        ax.axis('off')
        if name=='Reference':
            err_ax.axis('off')
            err_ax.text(.5,.5,'Absolute error\n(nN)',ha='center',va='center',transform=err_ax.transAxes)
        else:
            er=err_ax.imshow(abs(maps[name]-maps['Reference']),origin='lower',cmap='magma',vmin=0,vmax=scale,interpolation='nearest')
            err_ax.set_title('Mean |error| '+f"{1000*np.mean(abs(maps[name]-maps['Reference'])):.0f} pN")
            err_ax.axis('off')
    fig.colorbar(im,ax=axes[0],label='Retraction minimum (nN)',shrink=.8,extend='both')
    fig.colorbar(er,ax=axes[1],label='Absolute error (nN)',shrink=.8,extend='max')
    fig.suptitle(f'{tag}   /   Uniform 100 of 612 points   /   Full XY map',weight='bold')
    fig.savefig(out/(tag+'_minimum.png'),dpi=135)
    plt.close(fig)

def curve_figure(v,curves,a,tag,out):
    h,w,d=v.shape
    # Fixed geometric center and a fixed quarter position. No quality-based selection.
    locs=[(h//2,w//2),(h//4,w//4)]
    fig,axes=plt.subplots(2,2,figsize=(12,6.6),layout='constrained')
    colors={'PCHIP':'#bb7929','Ridge XY':'#4c81a1','CNN XY':'#00796b'}
    for (y,x),(main,err) in zip(locs,axes):
        ref=v[y,x]
        main.plot(ref,c='#1a2025',lw=2,label='Reference')
        for name,c in colors.items():
            z=curves[name][y*w+x]
            main.plot(z,label=name,c=c,lw=1,alpha=.85)
            err.plot(z-ref,label=name,c=c,lw=1)
        main.scatter(a,ref[a],s=7,c='#1a2025',label='Measured',zorder=4)
        main.set(title=f'Pixel ({y}, {x})',xlabel='Cycle index',ylabel='Force (nN)')
        err.set(title='Reconstruction minus reference',xlabel='Cycle index',ylabel='Force error (nN)')
        main.grid(alpha=.2);err.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,loc='best')
    fig.suptitle(f'{tag} — full-field reconstruction at 100 samples',weight='bold')
    fig.savefig(out/(tag+'_curves.png'),dpi=135);plt.close(fig)

def choose_inputs(scans,hold):
    rng=np.random.default_rng(SEED+hold)
    tr=[r['patch'][rng.choice(len(r['patch']),min(len(r['patch']),4096),replace=False)]
        for j,r in enumerate(scans) if j!=hold]
    a,_=mask(tr[0].shape[-1],100)
    x=np.concatenate([p[:,:,a] for p in tr])
    y=np.concatenate([p[:,4] for p in tr])
    return a,x,y

def full_run(out):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(torch.__version__,device,flush=True)
    if device=='cuda':print(torch.cuda.get_device_name(0),flush=True)
    scans=read_all(out,8192)
    files=sorted(p for p in (BASE/'data').rglob('*') if p.is_file() and p.suffix.lower()=='.nhf')
    names=pd.read_csv(out/'inputs.csv').query("status=='OK'").set_index('scan_id').file.to_dict()
    rows=[]
    for hold,test in enumerate(scans):
        tag=test['tag']
        file=next(p for p in files if p.name==names[tag])
        print('Reconstructing',tag,file.name,flush=True)
        a,x,y=choose_inputs(scans,hold)
        with NHFFile(file) as f:
            j=int(tag.split('.')[1])-1 if '.' in tag else 0
            v,meta=load(list(f.measurements.values())[j])
        h,w,d=v.shape
        xt,sparse=sparse_patches(v,a)
        ref=v.reshape(-1,d)
        turn=meta['turn']
        maps={'Reference':v[:,:,turn:].min(2)}
        # Keep only two predeclared examples per method on disk; full prediction for
        # the first holdout is additionally saved locally for inspection.
        locs=[(h//2,w//2),(h//4,w//4)]
        examples={}
        for name,pred in predictions(x,y,xt,a,device,12):
            stats=evaluate(ref,pred,a,turn)
            rows.append(dict(scan=tag,method=name,points=len(a),full_points=d,pixels=len(pred),**stats))
            pd.DataFrame(rows).to_csv(out/'full_scores.csv',index=False)
            print(name,stats['relative_error_pct'],stats['minimum_mae_pN'],flush=True)
            if name in ('PCHIP','Ridge XY','CNN XY'):
                maps[name]=pred[:,turn:].min(1).reshape(h,w)
                examples[name]={yy*w+xx:pred[yy*w+xx].copy() for yy,xx in locs}
            if name=='Ridge XY' and hold==0:
                # The first holdout is fixed in advance. Use local files, excluded from mail.
                np.save(out/(tag+'_ridge_XY_full_nN.npy'),pred.reshape(h,w,d))
                np.savez_compressed(out/(tag+'_sparse_nN.npz'),force=sparse,indices=a,full_points=d,turn=turn)
            del pred
        maps_figure(maps,tag,out)
        curve_figure(v,examples,a,tag,out)
        del x,y,xt,sparse,v,ref,maps,examples
    df=pd.DataFrame(rows)
    med=df.groupby('method').median(numeric_only=True).reset_index()
    med.to_csv(out/'full_medians.csv',index=False)
    page='''<!doctype html><meta charset="utf-8"><title>Full-field reconstruction</title>
<style>body{font:16px/1.5 system-ui;color:#172f43;max-width:1250px;padding:3%;margin:auto}img{width:100%}td,th{padding:7px;border-bottom:1px solid #dfe7ed;text-align:right}div{overflow:auto}</style>
<h1>Reconstructing every force curve with 100 measurements</h1>
<p>Uniform index selection, leave-one-scan-out fitting as in the previous benchmark. All XY pixels are reconstructed, with replicated sparse neighbours at the boundaries. The full reference is used only for evaluation and map display when held out. Median metrics weight each scan equally. The first held-out scan's ridge reconstruction and sparse input are stored locally as NumPy arrays. This experiment simulates sampling of the 4.9 kHz acquisitions. It does not validate true high-speed force curves.</p>'''
    page+='<div>'+med.to_html(index=False,float_format=lambda x:f'{x:.3f}')+'</div>'
    for scan in scans:
        tag=scan['tag']
        page+=f'<h2>{tag}</h2><img src="{tag}_minimum.png"><img src="{tag}_curves.png">'
    (out/'report.html').write_text(page,encoding='utf-8')
    return len(scans),device,len(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    try:
        # First scan: roughly 0.75 GB for the saved reconstruction and sparse data.
        if shutil.disk_usage(out).free<2_000_000_000:raise RuntimeError('Need 2 GB free space in project results')
        n,device,rows=full_run(out)
        s=dict(status='OK',scans=n,rows=rows,device=device,elapsed_seconds=time.time()-start)
    except Exception as e:
        s=dict(status='ERROR',error=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.time()-start)
        print(s['traceback'],flush=True)
    (out/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    with zipfile.ZipFile(out/'AFM-uniform-full-results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.is_file() and p.suffix in ('.csv','.png','.html','.json'):z.write(p,p.name)
    print(s,flush=True)
    return 0 if s['status']=='OK' else 1

if __name__=='__main__':raise SystemExit(main())
