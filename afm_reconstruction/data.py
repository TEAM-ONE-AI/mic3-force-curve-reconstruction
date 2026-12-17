"""Calibrated WaveMode NHF loading and input hashing."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3", OMP_NUM_THREADS="3", MPLBACKEND="Agg")
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from NSFopen.read.nhf import NHFFile, WaveModeNMA

BASE = Path(__file__).resolve().parents[1]

def load(m):
    w=WaveModeNMA(m)
    h,width=w.shape
    d=w.samples
    scan='Forward' if 'Forward' in w.scans else w.scans[0]
    if min(h,width)<16 or w.n_points!=h*width or len(w._fast(scan))!=h*width*d:
        raise ValueError('Incomplete map or incompatible grid')
    scale=w.sensitivity*w.spring_constant*1e9
    if not np.isfinite([w.sensitivity,w.spring_constant,w.frequency,scale]).all() or min(w.sensitivity,w.spring_constant,w.frequency)<=0:
        raise ValueError('Check force calibration or drive frequency')
    c=w.curve((0,0),scan=scan)
    if not 1<=c.turn<d-1:
        raise ValueError('Invalid reference turning point')
    v=np.empty((h*width,d),dtype='f')
    step=max(1,2_000_000//d)
    for i in range(0,len(v),step):
        j=min(len(v),i+step)
        v[i:j]=w.interaction(i,j,scan)*scale
        if not np.isfinite(v[i:j]).all():
            raise ValueError('Nonfinite calibrated force')
    v=v.reshape(h,width,d)
    for y,x in [(0,0),(h//2,width//2),(h-1,width-1)]:
        np.testing.assert_allclose(v[y,x],w.curve((y,x),scan=scan).force*1e9,rtol=1e-5,atol=1e-5)
    info=dict(scan=scan,rows=h,cols=width,samples=d,turn=c.turn,drive_Hz=w.frequency,
              width_um=w.size[0]*1e6,height_um=w.size[1]*1e6,sensitivity_nm_V=w.sensitivity*1e9,
              spring_N_m=w.spring_constant,force_min_nN=float(v.min()),force_max_nN=float(v.max()))
    return v,info

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()
