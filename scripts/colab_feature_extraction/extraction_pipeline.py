"""Feature extraction from raw CARE-PD data (run on Google Colab or any Linux machine with internet access).
Consolidates, with UNCHANGED logic, the code cells that were executed in Colab during Stages 03-05
(see 06_EXECUTED_NOTEBOOKS in the stage archives). Paths are arguments; nothing is hardcoded.

Subcommands (run in this order):
  setup        clone CARE-PD and Shen codabench at pinned commits, fetch checkpoint, build SMPL npz, download data at pinned revision
  meta         E-LC / KUL-DT-T walk metadata and the list of E-LC participants with both medication states (elc_keep.txt)
  magf         MotionAGFormer joint-mean features for a cohort (Shen extract_feats functions; side_glob; 81-frame clips; min 15 frames)
  identity     compare re-extracted features with an archived npz (cosine)
  speed_arch   ARCHIVED speed features (features_archived.py; original pickle; smallest-range vertical axis) for paired E-LC (Stage 03 as-run)
  segment      frozen walking-segmentation rule + QC (Stage 05 addendum, sha256 4059949c...)
  walkonly     MAGF features on walking segments (Stage 05)
  speed_fixed  CORRECTED speed features (features_fixed.py; canonical pickles; vertical axis = y) for labelled cohorts + E-LC full + walking-only
Example:  python extraction_pipeline.py setup --work /content/work ; python extraction_pipeline.py magf --work /content/work --cohort E-LC --keep /content/work/elc_keep.txt --out magf_E-LC.npz
"""
import argparse, os, sys, json, subprocess, time, pickle, hashlib
import numpy as np

REV = 'd53fe929aaacbd6822bcad5ef2b1d215401800b7'
CAREPD_COMMIT = '9bc22b0258b15369cd8b62f2de20c70b3754349f'; SHEN_COMMIT = 'a3c7ad5d226e09e9151d7ba59ce765e37315a91a'
CKPT_GDOWN = '1n-iZFKWmcy6UIQgW9YAkT4Y2DQILSIrp'; MD5 = {'motionagformer-s-h36m.pth.tr': '2c0d06b6a60610f080661c46c6f5f231', 'J_regressor_h36m_correct.npy': '57176924f79106f64dcafd64d4a1df6d'}
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'src'))
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def sh(c): r = subprocess.run(c, shell=True, capture_output=True, text=True); print(c[:100], '->', r.returncode, (r.stdout + r.stderr)[-400:]); return r


def setup(a):
    W = a.work; os.makedirs(W, exist_ok=True); os.chdir(W)
    sh(f'[ -d CARE-PD ] || git clone -q https://github.com/TaatiTeam/CARE-PD.git; cd CARE-PD && git checkout -q {CAREPD_COMMIT}')
    sh(f'[ -d shen_codabench ] || git clone -q https://github.com/jlshen025/codabench.git shen_codabench; cd shen_codabench && git checkout -q {SHEN_COMMIT}')
    sh('pip -q install gdown smplx huggingface_hub')
    sh(f'cd CARE-PD/assets && ([ -f Pretrained_checkpoints.zip ] || gdown -q {CKPT_GDOWN}) && unzip -oq Pretrained_checkpoints.zip')
    A = f'{W}/shen_codabench/mocha/assets'
    sh(f'cp {W}/CARE-PD/data/preprocessing/common/J_regressor_h36m_correct.npy {A}/ && cp {W}/CARE-PD/assets/Pretrained_checkpoints/motionagformer/motionagformer-s-h36m.pth.tr {A}/')
    if not os.path.exists(f'{A}/smpl_neutral_clean.npz'):
        sh(f'cd {A} && python extract_smpl_npz.py --pkl {W}/CARE-PD/data/preprocessing/common/body_models/smpl/SMPL_NEUTRAL.pkl --out {A}/smpl_neutral_clean.npz')
    for f, h in MD5.items():
        got = md5(f'{A}/{f}'); print(f, got, 'OK' if got == h else 'MISMATCH (expected %s)' % h); assert got == h
    from huggingface_hub import hf_hub_download
    for c in ['3DGait', 'BMCLab', 'PD-GaM', 'T-SDU-PD', 'E-LC']:
        hf_hub_download('vida-adl/CARE-PD', f'{c}.pkl', repo_type='dataset', local_dir=f'{W}/raw', revision=REV)
        hf_hub_download('vida-adl/CARE-PD', f'Canonicalized_SMPL_pickles/{c}_canonical.pkl', repo_type='dataset', local_dir=f'{W}/raw', revision=REV)
    sh(f'cd {W} && sha256sum raw/*.pkl raw/Canonicalized_SMPL_pickles/*.pkl > raw_pickles_sha256.txt; cat raw_pickles_sha256.txt')


def meta(a):
    import pandas as pd
    W = a.work; rows = []
    d = pickle.load(open(f'{W}/raw/Canonicalized_SMPL_pickles/E-LC_canonical.pkl', 'rb'))
    for s, ws in d.items():
        for w, v in ws.items():
            rows.append(dict(subject=str(s), walk=str(w), T=int(np.asarray(v['pose']).shape[0]), fps=v.get('fps'), upd=v.get('UPDRS_GAIT'), med=v.get('medication'), other=v.get('other')))
    df = pd.DataFrame(rows); df.to_csv(f'{W}/E-LC_walk_meta.csv', index=False)
    keep = sorted(set('E-LC/' + df.subject[df.groupby('subject').med.transform('nunique') == 2]))
    open(f'{W}/elc_keep.txt', 'w').write('\n'.join(keep)); print('E-LC participants with both states:', len(keep))


def _magf_env(W):
    sys.path.insert(0, f'{W}/shen_codabench/mocha/training/lib')
    import torch, extract_feats as E
    from smpl_fk import SMPLH36M
    torch.set_num_threads(os.cpu_count()); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return E, SMPLH36M(device=dev), E.build_encoder(E.CKPT, dev), dev


def magf(a):
    W = a.work; E, smpl, enc, dev = _magf_env(W)
    from dataio import load_cohort
    KEEP = set(open(a.keep).read().split()) if a.keep else None
    out = a.out; part = out.replace('.npz', '_partial.npz'); X, co, su, wa, nfr = [], [], [], [], []; done = set(); t0 = time.time()
    if os.path.exists(part):
        zp = np.load(part, allow_pickle=True); X = list(zp['X']); co = list(zp['cohort']); su = list(zp['subject']); wa = list(zp['walk']); nfr = list(zp['n_frames30']); done = set(wa)
    for k, s in enumerate(load_cohort(a.cohort, data_dir=f'{W}/raw/Canonicalized_SMPL_pickles', labeled_only=False)):
        if s['walk'] in done: continue
        if KEEP and s['subject'] not in KEEP: continue
        if a.limit and len(X) >= a.limit: break
        stride = max(1, int(round(float(s['fps']) / 30.0))); pose, trans = s['pose'][::stride], s['trans'][::stride]
        if pose.shape[0] < 15: continue
        j = smpl.joints(pose, trans); fw = E.encode_walk(enc, j, ['side_glob'], dev)
        X.append(fw['side_glob']['mean'].mean(0)); co.append(s['cohort']); su.append(s['subject']); wa.append(s['walk']); nfr.append(pose.shape[0])
        if len(X) % 10 == 0: np.savez_compressed(part, X=np.asarray(X, np.float16), cohort=np.asarray(co), subject=np.asarray(su), walk=np.asarray(wa), n_frames30=np.asarray(nfr))
    np.savez_compressed(out, X=np.asarray(X, np.float16), cohort=np.asarray(co), subject=np.asarray(su), walk=np.asarray(wa), n_frames30=np.asarray(nfr))
    print('DONE', a.cohort, len(X), round(time.time() - t0, 1), 's')


def identity(a):
    A = np.load(a.archived, allow_pickle=True); B = np.load(a.new, allow_pickle=True)
    ka = {f'{s}/{w}': i for i, (s, w) in enumerate(zip(A['subject'], A['walk']))}; ix = [ka[f'{s}/{w}'] for s, w in zip(B['subject'], B['walk'])]
    x, y = A['X'][ix].astype(np.float64), B['X'].astype(np.float64); cos = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
    r = dict(n=len(ix), cos_median=float(np.median(cos)), cos_min=float(cos.min()), max_abs_diff=float(np.abs(x - y).max())); print(json.dumps(r)); return r


def speed_arch(a):
    import pandas as pd, importlib.util
    spec = importlib.util.spec_from_file_location('features_archived', f'{SRC}/features_archived.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    keep = set(open(a.keep).read().split()); d = pickle.load(open(f'{a.work}/raw/E-LC.pkl', 'rb'))
    rows = [F.proc(('E-LC', s, w, v)) for s, ws in d.items() if f'E-LC/{s}' in keep for w, v in ws.items()]
    pd.DataFrame(rows).to_parquet(a.out); print('archived-axis E-LC features', len(rows))


FS = 30
def _ma(x, w): k = np.ones(w) / w; return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode='edge'), k, mode='valid')
def segment_rec(pose, trans, fps):
    from scipy.spatial.transform import Rotation as Rot
    st = max(1, int(round(float(fps) / FS))); p = np.asarray(pose)[::st]; t = np.asarray(trans, float)[::st]; T = len(t)
    h = t[:, 1]; upright = h > np.percentile(h, 90) - 0.12
    v = np.r_[0, np.linalg.norm(np.diff(t[:, [0, 2]], axis=0), axis=1) * FS]; v = _ma(v, 15)
    fwd = Rot.from_rotvec(p[:, :3]).apply([0, 0, 1]); yaw = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2])); yr = np.degrees(np.r_[0, np.diff(yaw)] * FS); yr = _ma(yr, 15)
    w = upright & (v > 0.15) & (np.abs(yr) < 45); i = 0
    while i < T:
        if not w[i]:
            j = i
            while j < T and not w[j]: j += 1
            if i > 0 and j < T and (j - i) <= 9: w[i:j] = True
            i = j
        else: i += 1
    segs = []; i = 0
    while i < T:
        if w[i]:
            j = i
            while j < T and w[j]: j += 1
            if j - i >= 45: segs.append((i, j))
            i = j
        else: i += 1
    return dict(segs=segs, T=T, h=h, v=v, yr=yr)


def segment(a):
    W = a.work; qc = {}
    g = pickle.load(open(f'{W}/raw/Canonicalized_SMPL_pickles/3DGait_canonical.pkl', 'rb'))
    fr = [sum(b - x for x, b in r['segs']) / r['T'] for r in (segment_rec(v['pose'], v['trans'], v['fps']) for ws in g.values() for v in ws.values())]
    qc['C1_3DGait_median_walking_fraction'] = float(np.median(fr))
    d = pickle.load(open(f'{W}/raw/Canonicalized_SMPL_pickles/E-LC_canonical.pkl', 'rb')); SEG = {}
    for s, ws in d.items():
        for w, v in ws.items():
            r = segment_rec(v['pose'], v['trans'], v['fps']); SEG[f'E-LC/{s}/{w}'] = dict(segs=[(int(x), int(y)) for x, y in r['segs']], T=int(r['T']))
    qc['C2_ELC_share_with_segment'] = float(np.mean([len(x['segs']) > 0 for x in SEG.values()]))
    json.dump(SEG, open(a.out, 'w')); print(json.dumps(qc))


def walkonly(a):
    W = a.work; E, smpl, enc, dev = _magf_env(W)
    SEG = json.load(open(a.segments)); keep = set(open(a.keep).read().split())
    d = pickle.load(open(f'{W}/raw/Canonicalized_SMPL_pickles/E-LC_canonical.pkl', 'rb')); keys, Xs, nseg, wf, Ts = [], [], [], [], []
    for s, ws in d.items():
        if f'E-LC/{s}' not in keep: continue
        for w, v in ws.items():
            k = f'E-LC/{s}/{w}'; st = max(1, int(round(float(v['fps']) / 30.0)))
            pose = np.asarray(v['pose'], np.float32)[::st]; trans = np.asarray(v['trans'], np.float32)[::st]; feats, ncl, dur = [], [], []
            for x, y in SEG[k]['segs']:
                j = smpl.joints(pose[x:y], trans[x:y]); cl, pm = E.clips_from(E.project(j, 'side_glob'))
                fw = E.encode_walk(enc, j, ['side_glob'], dev); feats.append(fw['side_glob']['mean'].mean(0)); ncl.append(cl.shape[0]); dur.append(y - x)
                if a.limit and len(keys) >= a.limit: break
            keys.append(k); Xs.append(np.average(np.stack(feats), axis=0, weights=ncl) if feats else np.full(512, np.nan)); nseg.append(len(feats)); wf.append(int(np.sum(dur))); Ts.append(SEG[k]['T'])
            if a.limit and len(keys) >= a.limit: break
        if a.limit and len(keys) >= a.limit: break
    np.savez_compressed(a.out, X=np.asarray(Xs, np.float32), key=np.asarray(keys), n_segments=np.asarray(nseg, float), walk_frames=np.asarray(wf, float), T=np.asarray(Ts, float))
    print('walking-only features', len(keys))


def speed_fixed(a):
    import pandas as pd, importlib.util
    spec = importlib.util.spec_from_file_location('features_fixed', f'{SRC}/features_fixed.py'); FF = importlib.util.module_from_spec(spec); spec.loader.exec_module(FF)
    W = a.work; cols = ['speed_median', 'cadence_spm', 'step_len_proxy', 'stride_freq', 'straightness', 'net_disp_speed']; rows = []
    for c in ['3DGait', 'BMCLab', 'PD-GaM', 'T-SDU-PD']:
        d = pickle.load(open(f'{W}/raw/Canonicalized_SMPL_pickles/{c}_canonical.pkl', 'rb'))
        for s, ws in d.items():
            for w, v in ws.items():
                f = FF.walk_features(v['pose'], v['trans'], float(v['fps'])); rows.append(dict(scope='labelled_full', cohort=c, subject=str(s), walk=str(w), **{k: f[k] for k in cols}))
    SEG = json.load(open(a.segments)); keep = set(open(a.keep).read().split())
    d = pickle.load(open(f'{W}/raw/Canonicalized_SMPL_pickles/E-LC_canonical.pkl', 'rb'))
    for s, ws in d.items():
        if f'E-LC/{s}' not in keep: continue
        for w, v in ws.items():
            fps = float(v['fps']); st = max(1, int(round(fps / 30))); P = np.asarray(v['pose']); T = np.asarray(v['trans'])
            f = FF.walk_features(P, T, fps); rows.append(dict(scope='ELC_full', cohort='E-LC', subject=str(s), walk=str(w), **{k: f[k] for k in cols}))
            segs = SEG[f'E-LC/{s}/{w}']['segs']; fs = [FF.walk_features(P[x * st:y * st], T[x * st:y * st], fps) for x, y in segs]; du = [y - x for x, y in segs]
            agg = {k: float(np.nansum([q[k] * u for q, u in zip(fs, du)]) / np.sum([u for q, u in zip(fs, du) if q[k] == q[k]])) for k in cols}
            rows.append(dict(scope='ELC_walkonly', cohort='E-LC', subject=str(s), walk=str(w), **agg))
    pd.DataFrame(rows).to_csv(a.out, index=False); print('rows', len(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--work', required=False); ap.add_argument('--cohort'); ap.add_argument('--keep'); ap.add_argument('--out')
    ap.add_argument('--archived'); ap.add_argument('--new'); ap.add_argument('--segments'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); dict(setup=setup, meta=meta, magf=magf, identity=identity, speed_arch=speed_arch, segment=segment, walkonly=walkonly, speed_fixed=speed_fixed)[a.cmd](a)
