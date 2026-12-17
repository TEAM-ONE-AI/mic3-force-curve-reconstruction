"""Audit the archived results without raw inputs or GPU."""
import argparse,csv,statistics,math
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
R=parser.parse_args().results
def rows(pattern):
    return list(csv.DictReader(next(R.glob(pattern)).open(newline='',encoding='utf-8-sig')))
def median(xs):return statistics.median(map(float,xs))
def close(a,b):return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8)
scores=rows('compression_sweep/scores.csv');med=rows('compression_sweep/medians.csv')
assert len(scores)==1260
scans={f'S{i:02}' for i in range(3,10)}
methods={'Mean','Linear','PCHIP','Ridge','Ridge XY','CNN XY'}
budgets={r['points'] for r in scores};assert len(budgets)==30
assert {(r['scan'],r['points'],r['method']) for r in scores}=={(s,k,m) for s in scans for k in budgets for m in methods}
for r in scores:
    assert set(r['training_scans'].split(','))==scans-{r['scan']}
    assert int(r['train_pixels'])==24576 and int(r['test_pixels'])==8192
for r in med:
    group=[s for s in scores if s['points']==r['points'] and s['method']==r['method']]
    assert len(group)==7 and close(median(s['relative_error_pct'] for s in group),float(r['relative_error_pct']))
for k,winner,folder in [(100,'Ridge XY','precision_100'),(25,'CNN XY','precision_25')]:
    group=[r for r in med if int(r['points'])==k]
    best=min(group,key=lambda r:float(r['relative_error_pct']))
    assert best['method']==winner
    d=rows(folder+'/curvature.csv')
    s={r['scan']:float(r['mae_pN']) for r in d if r['method']==winner and r['quantile']=='99'}
    p={r['scan']:float(r['mae_pN']) for r in d if r['method']=='PCHIP' and r['quantile']=='99'}
    assert set(s)==scans and set(p)==scans and all(s[i]<p[i] for i in scans)
    basemed=median(p.values());winmed=median(s.values())
    print(f'{k} retained: Whole-curve {best["relative_error_pct"]}% ({winner}); sharpest 1% {basemed:.3f} -> {winmed:.3f} pN, {100*(1-winmed/basemed):.2f}% reduced; wins 7/7')
maps=rows('compression_sweep/feature_scores.csv');medmaps=rows('compression_sweep/feature_medians.csv')
assert len(maps)==42
for r in medmaps:
    group=[s for s in maps if s['metric']==r['metric'] and s['method']==r['method']]
    assert len(group)==7 and close(median(s['mae_pN'] for s in group),float(r['mae_pN']))
full=rows('full_field_100/full_scores.csv'); fullmed=rows('full_field_100/full_medians.csv')
assert len(full)==42
assert {(r['scan'],r['method']) for r in full}=={(s,m) for s in scans for m in methods}
assert all(int(r['pixels'])==262144 and int(r['points'])==100 for r in full)
for r in fullmed:
    g=[s for s in full if s['method']==r['method']]
    assert close(median(s['relative_error_pct'] for s in g),float(r['relative_error_pct']))
print('PASS: all fold IDs, 1,260 score rows, medians, sharp-feature wins, 42 full-field reconstruction scores and 42 full-map property scores.')
