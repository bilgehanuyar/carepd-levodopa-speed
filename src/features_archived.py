"""Interpretable biomechanical gait features from SMPL axis-angle pose + translation.
No SMPL body model needed (betas are zero for all walks -> identical body template).
Output: one row per walk."""
import pickle, numpy as np, pandas as pd, sys
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks, butter, filtfilt
from multiprocessing import Pool
RAW='/content/CARE_PD_Q1/data/raw'; OUT='/content/drive/MyDrive/CARE_PD_Q1'
FS=30.0
J = dict(pelvis=0,lhip=1,rhip=2,spine1=3,lknee=4,rknee=5,spine2=6,lankle=7,rankle=8,spine3=9,lfoot=10,rfoot=11,neck=12,lcollar=13,rcollar=14,head=15,lsho=16,rsho=17,lelb=18,relb=19,lwri=20,rwri=21)
ANG = ['lhip','rhip','lknee','rknee','lankle','rankle','spine1','spine2','spine3','neck','head','lsho','rsho','lelb','relb','lcollar','rcollar']
def resample(x, fps):
    T = x.shape[0]; t = np.arange(T)/fps; tn = np.arange(0, t[-1]+1e-9, 1/FS)
    if len(tn) < 2: return x
    return np.stack([np.interp(tn, t, x[:,k]) for k in range(x.shape[1])],1)
def lp(x, fc=6.0):
    if len(x) < 16: return x
    b,a = butter(2, fc/(FS/2)); return filtfilt(b,a,x,axis=0)
def stats(prefix, x, out):
    out[prefix+'_mean']=float(np.mean(x)); out[prefix+'_std']=float(np.std(x)); out[prefix+'_rom']=float(np.percentile(x,95)-np.percentile(x,5))
def dom_freq(x):
    x = x - x.mean(); n=len(x)
    if n < 32: return np.nan, np.nan
    f = np.fft.rfftfreq(n*4, 1/FS); P = np.abs(np.fft.rfft(x*np.hanning(n), n*4))**2
    m = (f>=0.3)&(f<=2.5)
    if P[m].sum()==0: return np.nan, np.nan
    i = np.argmax(P[m]); return float(f[m][i]), float(P[m][i]/P[(f>0.1)&(f<8)].sum())
def walk_features(pose, trans, fps):
    o = {}
    pose = resample(np.asarray(pose, np.float64), fps); trans = resample(np.asarray(trans, np.float64), fps)
    T = len(pose); o['n_frames30']=T; o['duration_s']=T/FS
    # euler angles of local joint rotations (degrees)
    for name in ANG:
        e = R.from_rotvec(pose[:, 3*J[name]:3*J[name]+3]).as_euler('XYZ', degrees=True)
        e = lp(np.unwrap(np.radians(e),axis=0)); e=np.degrees(e)
        for k,ax in enumerate('xyz'): stats(f'{name}_{ax}', e[:,k], o)
        o[f'{name}_mag_mean'] = float(np.degrees(np.linalg.norm(pose[:,3*J[name]:3*J[name]+3],axis=1)).mean())
    # global root orientation: angular speed (turning) and tilt variability
    g = R.from_rotvec(pose[:, :3]); dq = (g[1:]*g[:-1].inv()).magnitude()*FS if T>1 else np.zeros(1)
    o['root_angvel_mean']=float(np.degrees(dq).mean()); o['root_angvel_p95']=float(np.degrees(np.percentile(dq,95)))
    # translation: vertical axis = smallest range axis
    rng = np.ptp(trans,0); v = int(np.argmin(rng)); h=[k for k in range(3) if k!=v]
    th = lp(trans[:,h]); tv = lp(trans[:,v])
    vel = np.linalg.norm(np.diff(th,axis=0),axis=1)*FS if T>1 else np.zeros(1)
    o['speed_median']=float(np.median(vel)); o['speed_mean']=float(vel.mean()); o['speed_cv']=float(vel.std()/(vel.mean()+1e-6))
    o['net_disp_speed']=float(np.linalg.norm(th[-1]-th[0])/(T/FS)); o['straightness']=float(np.linalg.norm(th[-1]-th[0])/(vel.sum()/FS+1e-6))
    o['vert_rom']=float(np.percentile(tv,95)-np.percentile(tv,5)); o['vert_axis']=v
    # gait cycle from knee flexion (x euler of knees) difference signal
    lk = np.degrees(np.linalg.norm(pose[:,3*J['lknee']:3*J['lknee']+3],axis=1)); rk = np.degrees(np.linalg.norm(pose[:,3*J['rknee']:3*J['rknee']+3],axis=1))
    lk, rk = lp(lk), lp(rk)
    sf, pk = dom_freq(lk - rk)   # left-right alternation -> stride frequency
    o['stride_freq']=sf; o['cadence_spm']=sf*120 if sf==sf else np.nan; o['gait_periodicity']=pk
    o['step_len_proxy']=o['speed_median']/(sf*2) if (sf==sf and sf>0) else np.nan
    for side,x in (('l',lk),('r',rk)):
        o[f'{side}knee_flex_rom']=float(np.percentile(x,95)-np.percentile(x,5)); o[f'{side}knee_flex_max']=float(np.percentile(x,95))
        if sf==sf and sf>0 and T>=int(1.5*FS/sf):
            p,_ = find_peaks(x, distance=max(3,int(0.6*FS/sf)), prominence=5)
            iv = np.diff(p)/FS
            o[f'{side}stride_time_cv']=float(iv.std()/iv.mean()) if len(iv)>=2 else np.nan
            o[f'{side}n_strides']=len(p)
        else: o[f'{side}stride_time_cv']=np.nan; o[f'{side}n_strides']=0
    # arm swing: shoulder euler y/z rom proxies & asymmetry
    def asym(a,b): return float(abs(a-b)/(abs(a)+abs(b)+1e-6))
    o['knee_rom_asym']=asym(o['lknee_flex_rom'],o['rknee_flex_rom'])
    o['hip_rom_asym']=asym(o['lhip_x_rom'],o['rhip_x_rom'])
    o['sho_rom_asym']=asym(o['lsho_z_rom']+o['lsho_y_rom'],o['rsho_z_rom']+o['rsho_y_rom'])
    o['elb_rom_asym']=asym(o['lelb_y_rom']+o['lelb_z_rom'],o['relb_y_rom']+o['relb_z_rom'])
    o['arm_swing_total']=o['lsho_z_rom']+o['rsho_z_rom']+o['lsho_y_rom']+o['rsho_y_rom']
    o['trunk_flex_mean']=o['spine1_x_mean']+o['spine2_x_mean']+o['spine3_x_mean']
    # bilateral knee coordination (correlation of L and R; ~ -1 for anti-phase)
    o['knee_lr_corr']=float(np.corrcoef(lk,rk)[0,1]) if T>5 and lk.std()>0 and rk.std()>0 else np.nan
    # jerk / smoothness of horizontal speed
    o['speed_jerk']=float(np.abs(np.diff(vel,2)).mean()*FS*FS) if len(vel)>3 else np.nan
    return o
def proc(args):
    c, sid, wid, w = args
    try: f = walk_features(w['pose'], w['trans'], float(w['fps']))
    except Exception as e: f = {'error':str(e)}
    f.update(cohort=c, subject=str(sid), walk=str(wid), uid=f'{c}/{sid}', updrs=w['UPDRS_GAIT'], medication=w['medication'], other=w['other'], fps=w['fps'])
    return f
if __name__=='__main__':
    cohorts = sys.argv[1].split(',') if len(sys.argv)>1 else ['3DGait','BMCLab','PD-GaM','T-SDU-PD','DNE','E-LC','KUL-DT-T','T-LTC','T-SDU']
    rows=[]
    for c in cohorts:
        d = pickle.load(open(f'{RAW}/{c}.pkl','rb'))
        jobs = [(c,s,wid,w) for s,ws in d.items() for wid,w in ws.items()]
        with Pool(2) as p: rows += p.map(proc, jobs, chunksize=16)
        print(c, len(jobs), flush=True); del d, jobs
    df = pd.DataFrame(rows); tag = 'labeled' if len(cohorts)==4 else 'all'
    df.to_parquet(f'{OUT}/data/features_{tag}.parquet'); print(df.shape, 'errors', df.get('error', pd.Series(dtype=str)).notna().sum())
