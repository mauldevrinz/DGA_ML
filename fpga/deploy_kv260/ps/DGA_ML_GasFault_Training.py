# -*- coding: utf-8 -*-
"""
DGA E-Nose - Training (Google Colab)
=============================================
Dua tugas klasifikasi:
  1. GAS   : AIR, C2H2, C2H4, CH4, H2   (data/Dissolved_Gas/<gas>/SPxxC/PWMyy/*.csv)
  2. FAULT : N, D1, T1                  (data/Fault_Gas/<kelas>/SPxxC/*.csv)

Model: SNN (model utama, LIF + surrogate gradient) dan pembanding RF, SVM, Ridge, Ensemble.

Skema validasi (anti-overfitting):
  A. Test set 20% dikunci di awal (stratified kelas x SP x PWM) dan hanya dipakai SEKALI di akhir.
  B. Pada 80% data latih: Nested CV.
       - outer : StratifiedGroupKFold 5-fold, grup = kombinasi SP x PWM.
                 Siklus berulang pada kondisi yang sama tidak pernah sekaligus ada di latih dan validasi,
                 sehingga skor tidak menggelembung karena rekaman yang mirip.
       - inner : GridSearchCV 3-fold (grup sama) untuk memilih hyperparameter.
     Selisih akurasi latih vs validasi dilaporkan sebagai indikator overfitting.
  C. Uji ketahanan: Leave-One-Temperature-Out dan Leave-One-PWM-Out pada seluruh data.
  D. Model final dilatih ulang pada seluruh data dan disimpan (joblib).

Cara pakai di Colab:
  1. Upload folder data (berisi Dissolved_Gas, Fault_Gas, Unseen) ke folder yang sama dengan program ini.
  2. Ubah DATA_ROOT di bawah bila lokasinya berbeda.
  3. Jalankan: !python DGA_ML_GasFault_Training.py   (atau tempel ke satu sel)
"""
import os, re, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import torch, joblib
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.model_selection import (train_test_split, StratifiedGroupKFold, GridSearchCV,
                                     LeaveOneGroupOut, cross_val_predict)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------------- konfigurasi
# Lokasi otomatis: folder data dan folder hasil berada di folder yang SAMA dengan program ini
# (mis. /content/drive/MyDrive/Project_DGA/data). Isi DGA_DATA_ROOT bila data ada di tempat lain.
HERE      = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('DGA_DATA_ROOT', HERE / 'data'))
# data Unseen bisa dibaca langsung dari folder Google Drive (bukan dari zip): DGA_UNSEEN_ROOT=/content/drive/.../data/Unseen
UNSEEN_ROOT = Path(os.environ.get('DGA_UNSEEN_ROOT', HERE / 'data' / 'Unseen'))
OUT_DIR   = Path(os.environ.get('DGA_OUT_DIR', HERE / 'hasil_training'))
SEED = 42
N_MOS = 14                 # mos0..mos13 (mos14, mos15 tidak terpasang)
MIN_ROWS = 200             # rekaman lebih pendek ditolak
SKIP_ROWS = 10             # beberapa sampel pertama diabaikan saat hitung baseline (transien pompa)
SAT_MV = 3050              # kanal jenuh: 95% rekaman steady >= nilai ini (mentok ~3180 mV) -> dibuang
FLAT_SPREAD = 0.01         # kanal datar: (P95 - P5)/median steady antar-rekaman < 1% -> dibuang
MEDIAN_WIN = 5             # median filter anti-ripple/lonjakan (ganjil; 1 = tanpa filter)
TEST_SIZE = 0.20
WARMUP_IDLE_MIN = 60       # jeda antar rekaman (menit) yang dianggap sensor sempat idle
WARMUP_RECORDS = 3         # rekaman pertama setelah idle dibuang (sensor belum stabil; aturan program lama)
GATE_FACTOR = 1.5          # novelty gate: tolak bila jarak Mahalanobis > 1,5 x jarak maksimum data latih
REJECT_CONF = 0.70         # reject option: keyakinan < 70% -> "PERLU UKUR ULANG"
UNKNOWN = 'TIDAK DIKENAL'  # label untuk sampel di luar distribusi (mis. minyak non-trafo)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
np.random.seed(SEED); torch.manual_seed(SEED)
MOS = [f'mos{i}_mV' for i in range(N_MOS)]
TASKS = {
    'gas':   {'dir': 'Dissolved_Gas', 'classes': ['AIR', 'C2H2', 'C2H4', 'CH4', 'H2']},
    'fault': {'dir': 'Fault_Gas',     'classes': ['N', 'D1', 'T1']},
}

def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ----------------------------------------------------------------------------- data & fitur
def extract_features(df):
    """Fitur per rekaman: S = rata-rata 30% akhir (steady state), R = (S - baseline)/baseline.
    Sinyal lebih dulu dihaluskan dengan median filter (MEDIAN_WIN sampel, terpusat) untuk membuang
    ripple dan lonjakan sesaat tanpa menggeser level steady state."""
    x = df[MOS].astype(float).iloc[SKIP_ROWS:].reset_index(drop=True)
    if MEDIAN_WIN > 1:
        x = x.rolling(MEDIAN_WIN, center=True, min_periods=1).median()
    n = len(x)
    base = x.iloc[:max(3, n // 10)].mean()
    steady = x.iloc[-max(3, n * 3 // 10):].mean()
    resp = (steady - base) / (base.abs() + 1e-6)
    f = {f'S{i}': steady[c] for i, c in enumerate(MOS)}
    f.update({f'R{i}': resp[c] for i, c in enumerate(MOS)})
    return f

def drop_warmup(D, task):
    """Buang WARMUP_RECORDS rekaman pertama setelah sensor idle > WARMUP_IDLE_MIN menit (per kelas, urut waktu).
    Baseline MOS masih turun setelah idle (contoh D1: mos3 714 -> 484 -> 401 -> 345 mV), sehingga rekaman
    awal tidak mewakili respons sebenarnya. Waktu diambil dari timestamp di nama berkas."""
    if WARMUP_RECORDS <= 0: return D
    ts = pd.to_datetime(D.file.str.extract(r'(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})')[0], format='%Y-%m-%dT%H-%M-%S', errors='coerce')
    if ts.isna().all(): log(f'[{task}] pemanasan: timestamp tidak terbaca, aturan dilewati'); return D
    drop = []
    for c, idx in D.assign(ts=ts).sort_values('ts').groupby('cls').groups.items():
        t = ts.loc[idx]; gap = t.diff().dt.total_seconds().div(60)
        starts = [i for i, (k, gp) in enumerate(gap.items()) if pd.isna(gp) or gp > WARMUP_IDLE_MIN]
        for st in starts:
            sel = list(idx[st:st + WARMUP_RECORDS]); drop += sel
            g0 = gap.iloc[st]
            log(f'   pemanasan [{c}] setelah idle {"awal data" if pd.isna(g0) else f"{g0:.0f} mnt"}: buang '
                + ', '.join(f'SP{D.sp[i]}/PWM{D.pwm[i]}' for i in sel))
    log(f'[{task}] {len(drop)} rekaman pemanasan dibuang (aturan: {WARMUP_RECORDS} rekaman setelah idle > {WARMUP_IDLE_MIN} mnt)')
    return D.drop(index=drop).reset_index(drop=True)

# Sensor model fault dipilih dari gas kunci IEC 60599 (datasheet), bukan dari akurasi:
#   H2 (D1)        : mos6 MQ-8, mos8 TGS2600
#   CH4 (T1)       : mos2 MQ-4, mos12 TGS813
#   C2H4/C2H2      : tidak ada sensor selektif -> sensor hidrokarbon umum mos3 MQ-5, mos10 TGS2610, mos0 MQ-2
# Isi None untuk memakai semua kanal yang lolos cek jenuh/datar.
FAULT_SENSORS = None   # versi cadangan: semua 11 kanal yang lolos cek jenuh/datar

def select_channels(D, task=None):
    """Buang kanal yang jenuh atau hampir konstan (tidak memakai label, jadi tidak membocorkan kelas)."""
    drop = []
    for i in range(N_MOS):
        s = D[f'S{i}']; p5, p50, p95 = s.quantile([0.05, 0.5, 0.95])
        if p5 >= SAT_MV: drop.append((i, f'jenuh (P5 {p5:.0f} mV)'))
        elif (p95 - p5) / (abs(p50) + 1e-9) < FLAT_SPREAD: drop.append((i, f'hampir datar (rentang {(p95-p5)/abs(p50)*100:.2f}%)'))
    for i, why in drop: log(f'   kanal mos{i} dibuang: {why}')
    keep = [i for i in range(N_MOS) if i not in {d[0] for d in drop}]
    if task == 'fault' and FAULT_SENSORS:
        keep = [i for i in keep if i in FAULT_SENSORS]
        log('   sensor fault dipilih menurut gas kunci IEC 60599: ' + ', '.join(f'mos{i} {FAULT_SENSORS[i]}' for i in keep))
    return [f'S{i}' for i in keep] + [f'R{i}' for i in keep]

def model_size(m):
    """(jumlah parameter, ukuran KB). SNN: bobot+bias+scaler. Lainnya: ukuran pickle."""
    import pickle
    if isinstance(m, SNNClassifier):
        n = sum(p.numel() for p in m.net_.parameters()) + 2 * len(m.scaler_.mean_)
        return int(n), n * 4 / 1024
    return None, len(pickle.dumps(m)) / 1024

def load_task(task):
    cfg = TASKS[task]; rows, rejected = [], []
    files = [(cls, f) for cls in cfg['classes'] for f in sorted((DATA_ROOT / cfg['dir'] / cls).rglob('*.csv'))]
    # cache fitur: membaca ratusan CSV dari Google Drive lambat (~10 menit); run berikutnya cukup baca cache
    cache = OUT_DIR / f'cache_fitur_{task}.csv'
    key = f'{len(files)}|{MEDIAN_WIN}|{SKIP_ROWS}|' + str(sum(f.stat().st_size for _, f in files))
    if cache.exists() and (OUT_DIR / f'cache_fitur_{task}.key').read_text() == key:
        D = pd.read_csv(cache); log(f'[{task}] {len(D)} rekaman dari cache fitur ({cache.name})')
        print(pd.crosstab(D.sp, D.cls)[cfg['classes']].to_string()); return D
    for i, (cls, f) in enumerate(files, 1):
        if i % 100 == 0 or i == len(files): log(f'   membaca {i}/{len(files)} file ...')
        if True:
            sp = re.search(r'SP(\d+)C', str(f), re.I)
            pwm = re.search(r'pwm(\d+)', str(f), re.I)
            if not sp or not pwm: rejected.append((f.name, 'SP/PWM tidak terbaca')); continue
            try: df = pd.read_csv(f)
            except Exception as e: rejected.append((f.name, f'gagal dibaca: {type(e).__name__}')); continue
            if not set(MOS) <= set(df.columns): rejected.append((f.name, 'kolom mos tidak lengkap')); continue
            if len(df) < MIN_ROWS: rejected.append((f.name, f'pendek {len(df)} baris')); continue
            if (df[MOS] < 0).any().any(): rejected.append((f.name, 'MOS negatif')); continue
            if df[MOS].isna().any().any(): rejected.append((f.name, 'NaN')); continue
            d = {'file': f.name, 'cls': cls, 'sp': int(sp.group(1)), 'pwm': int(pwm.group(1))}
            d.update(extract_features(df)); rows.append(d)
    D = pd.DataFrame(rows)
    if D.empty:
        raise SystemExit(f'Tidak ada rekaman terbaca di {DATA_ROOT / cfg["dir"]}. Pastikan folder data '
                         f'(berisi Dissolved_Gas dan Fault_Gas) ada di {HERE}, atau set DGA_DATA_ROOT.')
    D['cond'] = 'SP' + D.sp.astype(str) + '_PWM' + D.pwm.astype(str)
    D.to_csv(cache, index=False); (OUT_DIR / f'cache_fitur_{task}.key').write_text(key)
    log(f'[{task}] {len(D)} rekaman dipakai, {len(rejected)} ditolak')
    for r in rejected: log(f'   ditolak: {r[0]} ({r[1]})')
    print(pd.crosstab(D.sp, D.cls)[cfg['classes']].to_string())
    return D

# ----------------------------------------------------------------------------- SNN
class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v); return (v > 0).float()
    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors; return g / (1.0 + 10 * v.abs()) ** 2   # fast-sigmoid surrogate

class _LIFNet(torch.nn.Module):
    """Input (direct encoding) -> 1 atau 2 lapisan LIF -> readout dari firing rate lapisan terakhir."""
    def __init__(self, n_in, hidden, n_out, steps, beta, dropout, n_layers=1):
        super().__init__()
        self.fc1 = torch.nn.Linear(n_in, hidden)
        self.fc2 = torch.nn.Linear(hidden, hidden) if n_layers == 2 else None
        self.out = torch.nn.Linear(hidden, n_out); self.drop = torch.nn.Dropout(dropout)
        self.steps, self.beta, self.n_layers = steps, beta, n_layers
    def forward(self, x):
        B = x.shape[0]
        m1 = torch.zeros(B, self.fc1.out_features, device=x.device); m2 = torch.zeros_like(m1)
        rate = torch.zeros_like(m1); i1 = self.fc1(x)
        for _ in range(self.steps):
            m1 = self.beta * m1 + i1; s1 = _Spike.apply(m1 - 1.0); m1 = m1 - s1
            if self.fc2 is None:
                rate = rate + s1; continue
            m2 = self.beta * m2 + self.fc2(self.drop(s1)); s2 = _Spike.apply(m2 - 1.0); m2 = m2 - s2
            rate = rate + s2
        return self.out(self.drop(rate / self.steps))

class SNNClassifier(BaseEstimator, ClassifierMixin):
    """SNN kompatibel scikit-learn. Early stopping memakai 15% data latih (stratified)."""
    def __init__(self, hidden=16, n_layers=1, steps=8, beta=0.9, lr=5e-3, weight_decay=1e-3, dropout=0.1,
                 epochs=300, patience=25, batch_size=128, random_state=SEED):
        self.hidden, self.n_layers, self.steps, self.beta, self.lr = hidden, n_layers, steps, beta, lr
        self.weight_decay, self.dropout, self.epochs, self.patience = weight_decay, dropout, epochs, patience
        self.batch_size, self.random_state = batch_size, random_state
    def fit(self, X, y):
        torch.manual_seed(self.random_state); rng = np.random.default_rng(self.random_state)
        self.scaler_ = StandardScaler().fit(X); X = self.scaler_.transform(X).astype(np.float32)
        self.classes_ = np.unique(y); yi = np.searchsorted(self.classes_, y)
        va = np.concatenate([rng.choice(np.flatnonzero(yi == k), max(1, int(0.15 * (yi == k).sum())), replace=False)
                             for k in range(len(self.classes_))])
        tr = np.setdiff1d(np.arange(len(yi)), va)
        Xt, yt = torch.tensor(X[tr], device=DEVICE), torch.tensor(yi[tr], device=DEVICE)
        Xv, yv = torch.tensor(X[va], device=DEVICE), torch.tensor(yi[va], device=DEVICE)
        net = _LIFNet(X.shape[1], self.hidden, len(self.classes_), self.steps, self.beta, self.dropout, self.n_layers).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
        best, best_state, wait = 1e9, None, 0; self.history_ = []
        for ep in range(self.epochs):
            net.train(); perm = torch.randperm(len(yt), device=DEVICE); tl = []
            for s in range(0, len(perm), self.batch_size):
                ix = perm[s:s + self.batch_size]
                xb = Xt[ix] + 0.05 * torch.randn_like(Xt[ix])           # noise augmentation (regularisasi)
                opt.zero_grad(); loss = lossf(net(xb), yt[ix]); loss.backward(); opt.step(); tl.append(loss.detach())
            net.eval()
            with torch.no_grad(): vl = lossf(net(Xv), yv).item()
            self.history_.append((ep + 1, float(torch.stack(tl).mean()), vl))
            if vl < best - 1e-4: best, wait = vl, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience: break
        net.load_state_dict(best_state); self.net_ = net.eval(); self.best_epoch_ = int(np.argmin([h[2] for h in self.history_]) + 1)
        return self
    def predict_proba(self, X):
        X = torch.tensor(self.scaler_.transform(X).astype(np.float32), device=DEVICE)
        with torch.no_grad(): return torch.softmax(self.net_(X), 1).cpu().numpy()
    def predict(self, X): return self.classes_[self.predict_proba(X).argmax(1)]

# ----------------------------------------------------------------------------- novelty gate
class NoveltyGate:
    """Gerbang data asing: jarak Mahalanobis (kovarians Ledoit-Wolf) fitur steady-state S terhadap data latih.
    Hanya memakai S karena level tunak sensor paling membedakan jenis minyak; R (relatif) mirip antar-minyak.
    Ambang = GATE_FACTOR x jarak maksimum data latih (tidak memakai data unseen sama sekali)."""
    def __init__(self, factor=GATE_FACTOR): self.factor = factor
    def fit(self, X, cols):
        from sklearn.covariance import LedoitWolf
        self.cols_ = [c for c in cols if c.startswith('S')]
        Z = np.asarray(X[self.cols_], float); self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-9
        lw = LedoitWolf().fit((Z - self.mu_) / self.sd_); self.prec_ = lw.precision_
        d = self.distance(X); self.train_max_ = float(d.max()); self.train_p99_ = float(np.percentile(d, 99))
        self.threshold_ = self.factor * self.train_max_
        return self
    def distance(self, X):
        Z = (np.asarray(pd.DataFrame(X)[self.cols_], float) - self.mu_) / self.sd_
        return np.sqrt(np.einsum('ij,jk,ik->i', Z, self.prec_, Z))
    def known(self, X): return self.distance(X) <= self.threshold_

def decide(model, Xm, gate=None, Xdf=None, reject=REJECT_CONF):
    """Keputusan akhir: TIDAK DIKENAL (gate) > PERLU UKUR ULANG (keyakinan rendah) > kelas prediksi."""
    pred = np.asarray(model.predict(Xm), dtype=object)
    conf = model.predict_proba(Xm).max(1) if hasattr(model, 'predict_proba') else np.ones(len(pred))
    status = np.where(conf < reject, 'PERLU UKUR ULANG', 'OK').astype(object)
    if gate is not None:
        dist = gate.distance(Xdf); unk = dist > gate.threshold_
        status[unk] = UNKNOWN
    else: dist = np.full(len(pred), np.nan)
    final = np.where(status == 'OK', pred, status)
    return pred, conf, dist, status, final

def session_key(name):
    """Satu sesi ukur = beberapa siklus dengan nama sama kecuali nomor siklus (cycle_01, cycle_02, ...)."""
    return re.sub(r'_cycle_\d+', '', re.sub(r'(_rapi)?\.(csv|xlsx|xls)$', '', str(name), flags=re.I), flags=re.I)

def decide_sessions(model, Xm, keys, gate=None, Xdf=None, reject=REJECT_CONF, use=None):
    """Keputusan per sesi: probabilitas semua siklus dirata-rata (model tanpa probabilitas: suara terbanyak);
    sesi TIDAK DIKENAL bila median jarak gate > ambang; PERLU UKUR ULANG bila keyakinan rata-rata < ambang."""
    keys = np.asarray(keys); res = {}
    P = model.predict_proba(Xm) if hasattr(model, 'predict_proba') else None
    pred = np.asarray(model.predict(Xm), dtype=object)
    dist = gate.distance(Xdf) if gate is not None else np.zeros(len(keys))
    use = np.ones(len(keys), bool) if use is None else np.asarray(use, bool)
    for k in pd.unique(keys):
        ix = keys == k
        if (ix & use).any(): ix = ix & use      # siklus pemanasan (cycle_01) tidak ikut keputusan sesi
        if P is not None:
            p = P[ix].mean(0); c, conf = model.classes_[p.argmax()], float(p.max())
        else:
            vc = pd.Series(pred[ix]).value_counts(); c, conf = vc.index[0], vc.iloc[0] / ix.sum()
        if gate is not None and np.median(dist[ix]) > gate.threshold_: h = UNKNOWN
        elif conf < reject: h = 'PERLU UKUR ULANG'
        else: h = c
        res[k] = {'n_siklus': int(ix.sum()), 'pred': c, 'conf': round(conf * 100, 1),
                  'jarak_median': round(float(np.median(dist[ix])), 2), 'hasil': h}
    return res

# ----------------------------------------------------------------------------- kandungan gas + IEC 60599
SENSOR = {0: 'MQ-2', 1: 'MQ-3', 2: 'MQ-4', 3: 'MQ-5', 4: 'MQ-6', 5: 'MQ-7', 6: 'MQ-8', 7: 'MQ-135', 8: 'TGS2600',
          9: 'TGS2611', 10: 'TGS2610', 11: 'TGS822', 12: 'TGS813', 13: 'MQ-9'}
# gas sasaran utama tiap sensor (datasheet)
GAS_OF = {'MQ-8': 'H2', 'TGS2600': 'H2', 'MQ-4': 'CH4', 'TGS813': 'CH4', 'TGS2611': 'CH4', 'MQ-7': 'CO', 'MQ-9': 'CO',
          'MQ-2': 'hidrokarbon', 'MQ-5': 'hidrokarbon', 'MQ-6': 'hidrokarbon', 'TGS2610': 'hidrokarbon',
          'MQ-3': 'uap organik', 'TGS822': 'uap organik', 'MQ-135': 'uap organik'}
# gas kunci IEC 60599 yang punya sensor; C2H2/C2H4 tidak punya sensor selektif -> diwakili 'hidrokarbon'
IEC_KEY = {'N': [], 'D1': ['H2', 'hidrokarbon'], 'T1': ['CH4', 'hidrokarbon']}

def _ch(c): return int(re.sub(r'\D', '', c))

def sensor_contrib(model, X, feats, ref):
    """Kontribusi sensor per rekaman (occlusion): turunnya probabilitas kelas terpilih (%) bila fitur S dan R
    sensor itu diganti rata-rata data latih. Makin besar = sensor makin menentukan keputusan."""
    X = np.asarray(X, float); P = model.predict_proba(X); k = P.argmax(1); base = P[np.arange(len(X)), k]; C = {}
    for i in sorted({_ch(c) for c in feats}):
        ix = [j for j, c in enumerate(feats) if _ch(c) == i]; Xo = X.copy(); Xo[:, ix] = np.asarray(ref)[ix]
        C[SENSOR[i]] = (base - model.predict_proba(Xo)[np.arange(len(X)), k]) * 100
    return pd.DataFrame(C)

def gas_evidence(C, S, S_ref_N):
    """Bukti gas per rekaman: kontribusi positif sensor dihitung untuk gas sasarannya HANYA bila respons S sensor itu
    di atas rata-rata minyak N (kehadiran gas menaikkan respons MOS). Hasil: porsi tiap gas (%), gas dominan, keyakinan."""
    up = pd.DataFrame({SENSOR[i]: np.asarray(S[f'S{i}']) > S_ref_N[f'S{i}'] for i in sorted({_ch(c) for c in S.columns})})
    E = C.clip(lower=0) * up[C.columns].values
    G = pd.DataFrame({g: E[[c for c in E.columns if GAS_OF[c] == g]].sum(1) for g in dict.fromkeys(GAS_OF[c] for c in E.columns)})
    tot = G.sum(1); Gp = G.div(tot.replace(0, np.nan), axis=0).fillna(0) * 100
    dom = G.idxmax(1).where(tot > 0, '-')
    return Gp.round(1), dom, Gp.max(1).round(1)

def iec_check(label, gas):
    if label not in IEC_KEY: return '-'
    if label == 'N': return 'Sesuai' if gas in ('-', 'CO', 'uap organik') else 'Tidak sesuai'
    return 'Sesuai' if gas in IEC_KEY[label] else 'Tidak sesuai'

def explain_fault(D, feat, finals, out):
    """Kontribusi sensor per kelas + gas dominan + kesesuaian IEC 60599 untuk tiap model final (data latih)."""
    scol = [c for c in feat if c.startswith('S')]
    S_N = D[D.cls == 'N'][scol].mean(); ref = D[feat].mean().values
    rows, iec = [], []
    log('F. Kontribusi sensor & kesesuaian IEC 60599 (occlusion pada seluruh data latih) ...')
    for name, m in finals.items():
        if not hasattr(m, 'predict_proba'): continue
        C = sensor_contrib(m, D[feat].values, feat, ref)
        Gp, dom, cf = gas_evidence(C, D[scol].reset_index(drop=True), S_N)
        for kls in ['N', 'D1', 'T1']:
            ix = (D.cls == kls).values
            for sn, v in C[ix].mean().items():
                rows.append({'model': name, 'kelas': kls, 'sensor': sn, 'gas_sasaran': GAS_OF[sn], 'kontribusi_%': round(v, 2)})
            gp = Gp[ix].mean(); g = gp.idxmax() if gp.max() > 0 else '-'
            iec.append({'model': name, 'kelas': kls, 'gas_dominan': g, 'keyakinan_%': round(gp.max(), 1),
                        'porsi': ', '.join(f'{k} {v:.0f}%' for k, v in gp.sort_values(ascending=False).items() if v > 0) or '-',
                        'gas_kunci_IEC': ', '.join(IEC_KEY[kls]) or 'tidak ada gas fault', 'IEC': iec_check(kls, g),
                        'rekaman_sesuai_%': round(np.mean([iec_check(kls, x) == 'Sesuai' for x in dom[ix]]) * 100, 1)})
            top = C[ix].mean().sort_values(ascending=False).index[:3]
            log(f'   {name} {kls}: sensor dominan {", ".join(f"{t} ({GAS_OF[t]})" for t in top)} | gas dominan {g} '
                f'({gp.max():.0f}%) | IEC {iec[-1]["IEC"]} ({iec[-1]["rekaman_sesuai_%"]:.0f}% rekaman sesuai)')
    pd.DataFrame(rows).to_csv(out / 'kontribusi_sensor.csv', index=False)
    pd.DataFrame(iec).to_csv(out / 'kesesuaian_iec.csv', index=False)
    log(f'   disimpan: {out / "kontribusi_sensor.csv"}, {out / "kesesuaian_iec.csv"}')

def read_any(path):
    if path.suffix.lower() in ('.xlsx', '.xls'):
        xl = pd.ExcelFile(path); return pd.read_excel(xl, sheet_name='Data' if 'Data' in xl.sheet_names else 0)
    return pd.read_csv(path)

def eval_unseen(task, feat, labels, finals, gate, out):
    """Uji data Unseen: folder kelas (N/D1/T1) harus benar, folder lain (minyak non-trafo) harus TIDAK DIKENAL."""
    root = UNSEEN_ROOT if UNSEEN_ROOT.exists() else DATA_ROOT / 'Unseen'
    if task != 'fault' or not root.exists(): return {}
    rows, feats = [], []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(q for q in sub.rglob('*') if q.suffix.lower() in ('.csv', '.xlsx', '.xls') and not q.name.startswith('~$')):
            try: df = read_any(f)
            except Exception as e: log(f'   unseen dilewati {f.name}: {type(e).__name__}'); continue
            if not set(MOS) <= set(df.columns) or len(df) < 20: continue
            rows.append({'folder': sub.name, 'file': f.name, 'sesi': session_key(f.name),
                         'harapan': sub.name if sub.name in labels else UNKNOWN}); feats.append(extract_features(df))
    if not rows: return {}
    U = pd.DataFrame(rows); F = pd.DataFrame(feats)
    U['jarak_gate'] = gate.distance(F).round(2)
    log(f'E. Uji data UNSEEN ({len(U)} rekaman): ' + ', '.join(f'{k} {v}' for k, v in U.folder.value_counts().items()))
    log(f'   novelty gate: ambang {gate.threshold_:.2f} (= {GATE_FACTOR} x maks latih {gate.train_max_:.2f})')
    res = {}
    for name, m in finals.items():
        pred, conf, dist, status, final = decide(m, F[feat].values, gate, F)
        U[f'pred_{name}'] = pred; U[f'conf_{name}'] = np.round(conf * 100, 1); U[f'hasil_{name}'] = final
        U[f'benar_{name}'] = (final == U.harapan).astype(int)
        tr = U.harapan != UNKNOWN
        r = {'unseen_trafo_acc': U.loc[tr, f'benar_{name}'].mean() * 100 if tr.any() else np.nan,
             'unseen_asing_ditolak': U.loc[~tr, f'benar_{name}'].mean() * 100 if (~tr).any() else np.nan}
        ses = decide_sessions(m, F[feat].values, U.sesi.values, gate, F)
        sv = U.drop_duplicates('sesi').set_index('sesi')
        ok = [ses[k]['hasil'] == sv.loc[k, 'harapan'] for k in ses]; trs = [sv.loc[k, 'harapan'] != UNKNOWN for k in ses]
        ok, trs = np.array(ok), np.array(trs)
        r['unseen_sesi_trafo'] = ok[trs].mean() * 100 if trs.any() else np.nan
        r['unseen_sesi_asing'] = ok[~trs].mean() * 100 if (~trs).any() else np.nan
        r['unseen_sesi_n'] = f'{int(ok[trs].sum())}/{int(trs.sum())} trafo, {int(ok[~trs].sum())}/{int((~trs).sum())} asing'
        U[f'hasil_sesi_{name}'] = U.sesi.map({k: v['hasil'] for k, v in ses.items()})
        res[name] = r
        per = {k: f"{g[f'benar_{name}'].sum()}/{len(g)}" for k, g in U.groupby('folder')}
        log(f'   {name}: unseen trafo benar {r["unseen_trafo_acc"]:.1f}% | minyak asing -> TIDAK DIKENAL '
            f'{r["unseen_asing_ditolak"]:.1f}% | per folder {per}')
        log(f'   {name} per SESI: {r["unseen_sesi_n"]}')
    U.to_csv(out / 'unseen_eval.csv', index=False); log(f'   detail disimpan ke {out / "unseen_eval.csv"}')
    return res

# ----------------------------------------------------------------------------- model & grid
def models():
    return {
        'SNN': (SNNClassifier(), {'hidden': [8, 16, 32], 'n_layers': [1, 2], 'steps': [4, 8]}),
        'RF': (RandomForestClassifier(random_state=SEED, n_jobs=-1),
               {'n_estimators': [50, 100], 'max_depth': [6, 10]}),
        'SVM': (make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
                {'svc__C': [1, 10, 100], 'svc__gamma': ['scale', 0.01]}),
        'Ridge': (make_pipeline(StandardScaler(), RidgeClassifier()), {'ridgeclassifier__alpha': [0.1, 1, 10]}),
        'Ensemble': (VotingClassifier([
                        ('svm', make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=SEED))),
                        ('lr', make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                        ('et', ExtraTreesClassifier(100, max_depth=10, random_state=SEED, n_jobs=-1))], voting='soft'), {}),
    }

# urutan "ukuran" kandidat untuk aturan one-standard-error (lebih kecil = lebih ringan)
SIZE_KEY = {
    'SNN': lambda p: (p['n_layers'] * p['hidden'] * (p['hidden'] if p['n_layers'] == 2 else 1), p['hidden'], p['steps']),
    'RF':  lambda p: (p['n_estimators'] * 2 ** p['max_depth'],),
}

def one_se_refit(key):
    """Pilih kandidat TERKECIL yang skornya >= skor terbaik - 1 simpangan baku (one-standard-error rule)."""
    def pick(cv):
        mean, std = np.asarray(cv['mean_test_score']), np.asarray(cv['std_test_score'])
        ok = np.flatnonzero(mean >= mean.max() - std[mean.argmax()])
        return int(min(ok, key=lambda i: key(cv['params'][i])))
    return pick

LAST_INNER = {}   # info inner CV terakhir (untuk laporan)

def tuned(est, grid, X, y, g, name=None):
    """Inner CV: GridSearch dengan StratifiedGroupKFold(3) supaya pemilihan hyperparameter juga bebas bocor."""
    if not grid: return clone(est).fit(X, y), {}
    gs = GridSearchCV(clone(est), grid, cv=StratifiedGroupKFold(3, shuffle=True, random_state=SEED),
                      scoring='f1_macro', n_jobs=1 if isinstance(est, SNNClassifier) else -1,
                      refit=one_se_refit(SIZE_KEY[name]) if name in SIZE_KEY else True, verbose=3)
    gs.fit(X, y, groups=g)
    cv = gs.cv_results_; top = int(np.argmax(cv['mean_test_score'])); i = gs.best_index_
    log(f'     inner CV terbaik: {cv["params"][top]} F1 {cv["mean_test_score"][top]*100:.2f}±{cv["std_test_score"][top]*100:.2f}%'
        + (f' | dipilih (one-SE, lebih ringan): {cv["params"][i]} F1 {cv["mean_test_score"][i]*100:.2f}%' if i != top else ''))
    LAST_INNER.update({'terbaik': cv['params'][top], 'f1_terbaik': round(cv['mean_test_score'][top] * 100, 2),
                       'dipilih': cv['params'][i], 'f1_dipilih': round(cv['mean_test_score'][i] * 100, 2)})
    m = gs.best_estimator_
    if isinstance(m, SNNClassifier): log(f'     SNN berhenti di epoch {len(m.history_)} (terbaik {m.best_epoch_})')
    return m, gs.best_params_

def plot_cm(y, p, labels, title, path):
    fig, ax = plt.subplots(figsize=(1.3 * len(labels) + 2.5, 1.2 * len(labels) + 2))
    ConfusionMatrixDisplay(confusion_matrix(y, p, labels=labels), display_labels=labels).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(title, fontsize=10); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

# ----------------------------------------------------------------------------- pipeline per tugas
def run_task(task):
    log(f'================ TUGAS: {task.upper()} ================')
    log(f'Membaca data {DATA_ROOT / TASKS[task]["dir"]} ...')
    D = load_task(task); labels = TASKS[task]['classes']
    D = drop_warmup(D, task)
    feat = select_channels(D, task)
    log(f'Fitur dipakai: {len(feat)} ({", ".join(feat)})')
    X, y, g = D[feat].values, D.cls.values, D.cond.values
    out = OUT_DIR / task; out.mkdir(exist_ok=True)
    kept = sorted({int(f[1:]) for f in feat})
    info = {'tugas': task, 'kelas': labels, 'n_rekaman': len(D), 'per_kelas': D.cls.value_counts().to_dict(),
            'sp': sorted(map(int, D.sp.unique())), 'pwm': sorted(map(int, D.pwm.unique())),
            'sebaran_sp': {str(k): {c: int(v) for c, v in r.items()} for k, r in pd.crosstab(D.sp, D.cls)[labels].iterrows()},
            'sebaran_pwm': {str(k): {c: int(v) for c, v in r.items()} for k, r in pd.crosstab(D.pwm, D.cls)[labels].iterrows()},
            'fitur': feat, 'kanal_dibuang': [f'mos{i}' for i in range(N_MOS) if i not in kept],
            'konfigurasi': {'FAULT_SENSORS': (', '.join(FAULT_SENSORS.values()) if FAULT_SENSORS else 'semua'), 'WARMUP_RECORDS': WARMUP_RECORDS, 'WARMUP_IDLE_MIN': WARMUP_IDLE_MIN, 'GATE_FACTOR': GATE_FACTOR, 'REJECT_CONF': REJECT_CONF, 'SKIP_ROWS': SKIP_ROWS, 'MEDIAN_WIN': MEDIAN_WIN, 'SAT_MV': SAT_MV, 'FLAT_SPREAD': FLAT_SPREAD,
                            'MIN_ROWS': MIN_ROWS, 'TEST_SIZE': TEST_SIZE, 'SEED': SEED, 'DEVICE': DEVICE,
                            'SNN_tetap': {k: v for k, v in SNNClassifier().get_params().items()
                                          if k not in ('hidden', 'n_layers', 'steps')}}}

    # A. test set terkunci
    strat = D.cls + '_' + D.cond                       # gas: 10 siklus per kelas x SP x PWM
    if strat.value_counts().min() < 2: strat = D.cls + '_SP' + D.sp.astype(str)   # fault: 1 rekaman per PWM
    itr, ite = train_test_split(np.arange(len(D)), test_size=TEST_SIZE, random_state=SEED, stratify=strat)
    log(f'A. Test terkunci: latih {len(itr)} | test {len(ite)} (dikunci, baru dipakai sekali di akhir tiap model)')
    summary = []; finals = {}
    gate = NoveltyGate().fit(D, feat)
    log(f'Novelty gate: {len(gate.cols_)} fitur S | jarak latih p99 {gate.train_p99_:.2f}, maks {gate.train_max_:.2f} '
        f'-> ambang {gate.threshold_:.2f}')
    joblib.dump(gate, out / 'novelty_gate.joblib')
    per_sampel = D.iloc[ite][['file', 'cls', 'sp', 'pwm']].reset_index(drop=True)
    M = models()
    for mi, (name, (est, grid)) in enumerate(M.items(), 1):
        t0 = time.time()
        n_cand = int(np.prod([len(v) for v in grid.values()])) if grid else 1
        log(f'---------- [{task}] MODEL {mi}/{len(M)}: {name} ({n_cand} kandidat hyperparameter) ----------')
        log(f'  B. Nested CV 5-fold (grup SP×PWM) ...')
        # B. nested CV pada data latih
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        va_acc, tr_acc, va_f1, folds = [], [], [], []; pred_cv = np.empty(len(itr), dtype=object)
        for k, (a, b) in enumerate(outer.split(X[itr], y[itr], g[itr])):
            A, Bv = itr[a], itr[b]
            log(f'  {name} fold{k + 1}/5 mulai (latih {len(A)} | validasi {len(Bv)}) ...')
            tf = time.time(); m, bp = tuned(est, grid, X[A], y[A], g[A], name)
            pb = m.predict(X[Bv]); pred_cv[b] = pb
            va_acc.append(accuracy_score(y[Bv], pb)); va_f1.append(f1_score(y[Bv], pb, average='macro'))
            tr_acc.append(accuracy_score(y[A], m.predict(X[A])))
            folds.append({'fold': k + 1, 'n_latih': len(A), 'n_val': len(Bv), 'latih': round(tr_acc[-1] * 100, 2),
                          'validasi': round(va_acc[-1] * 100, 2), 'f1_val': round(va_f1[-1] * 100, 2),
                          'gap': round((tr_acc[-1] - va_acc[-1]) * 100, 2), 'params': bp,
                          'epoch': len(m.history_) if isinstance(m, SNNClassifier) else None,
                          'waktu_s': round(time.time() - tf, 1)})
            log(f'  {name} fold{k + 1}: latih {tr_acc[-1]*100:.1f}% | validasi {va_acc[-1]*100:.1f}% {bp} ({time.time()-tf:.0f} s)')
        # final pada seluruh data latih -> uji SEKALI pada test terkunci
        log(f'  {name}: tuning final pada seluruh data latih ({len(itr)}) lalu uji pada test terkunci ({len(ite)}) ...')
        mf, bp = tuned(est, grid, X[itr], y[itr], g[itr], name); pt = mf.predict(X[ite])
        test_acc = accuracy_score(y[ite], pt)
        # prediksi per sampel test + waktu inferensi per sampel (satu rekaman sekali prediksi)
        per_sampel[f'pred_{name}'] = pt; per_sampel[f'benar_{name}'] = (pt == y[ite]).astype(int)
        if hasattr(mf, 'predict_proba'): per_sampel[f'conf_{name}'] = (mf.predict_proba(X[ite]).max(1) * 100).round(1)
        n_lat = min(100, len(ite)); tl0 = time.perf_counter()
        for j in ite[:n_lat]: mf.predict(X[j:j + 1])
        infer_ms = (time.perf_counter() - tl0) / n_lat * 1000
        log(f'  {name}: inferensi {infer_ms:.2f} ms/sampel (rata-rata {n_lat} sampel, satu per satu)')
        gap = np.mean(tr_acc) - np.mean(va_acc)
        summary.append({'model': name, 'cv_acc_mean': np.mean(va_acc) * 100, 'cv_acc_std': np.std(va_acc) * 100,
                        'cv_f1_macro': np.mean(va_f1) * 100, 'train_acc': np.mean(tr_acc) * 100,
                        'gap_train_val': gap * 100, 'test_acc': test_acc * 100,
                        'test_f1_macro': f1_score(y[ite], pt, average='macro') * 100,
                        'best_params': json.dumps(bp, default=str), 'waktu_s': time.time() - t0, 'infer_ms_per_sampel': round(infer_ms, 3),
                        'fold_detail': json.dumps(folds, default=str),
                        'inner_cv': json.dumps(dict(LAST_INNER) if grid else {}, default=str),
                        'test_per_kelas': json.dumps(classification_report(y[ite], pt, labels=labels, output_dict=True,
                                                                           zero_division=0), default=float)})
        LAST_INNER.clear()
        log(f'  {name}: CV {np.mean(va_acc)*100:.2f}±{np.std(va_acc)*100:.2f}% | gap {gap*100:.2f} | TEST {test_acc*100:.2f}%'
            + ('   <-- indikasi overfitting (gap > 5%)' if gap > 0.05 else ''))
        print(classification_report(y[ite], pt, labels=labels, digits=3))
        plot_cm(y[itr], pred_cv, labels, f'{task.upper()} {name} - nested CV 5-fold (grup SP×PWM)\nakurasi {np.mean(va_acc)*100:.1f}% ± {np.std(va_acc)*100:.1f}%', out / f'cm_{name}_cv.png')
        log(f'  {name}: menyimpan confusion matrix CV & test ke {out}')
        plot_cm(y[ite], pt, labels, f'{task.upper()} {name} - test terkunci {len(ite)} rekaman\nakurasi {test_acc*100:.1f}%', out / f'cm_{name}_test.png')

        # C. uji ketahanan (hyperparameter terbaik, tanpa tuning ulang)
        base = clone(mf); log(f'  C. Uji ketahanan {name}: LOTO (per suhu) & LOPO (per PWM) ...')
        for gname, gcol in [('LOTO', D.sp.values), ('LOPO', D.pwm.values)]:
            log(f'  {name} {gname}: {len(np.unique(gcol))} grup ...')
            p = np.empty(len(y), dtype=object)
            for v in np.unique(gcol):
                tf = time.time(); tr_, te_ = gcol != v, gcol == v
                p[te_] = clone(base).fit(X[tr_], y[tr_]).predict(X[te_])
                log(f'     {gname} tahan {"SP" if gname == "LOTO" else "PWM"}{v}: latih {tr_.sum()} | uji {te_.sum()} | '
                    f'akurasi {accuracy_score(y[te_], p[te_])*100:.1f}% ({time.time()-tf:.0f} s)')
            per = {int(v): round(accuracy_score(y[gcol == v], p[gcol == v]) * 100, 1) for v in np.unique(gcol)}
            summary[-1][f'{gname}_acc'] = accuracy_score(y, p) * 100; summary[-1][f'{gname}_per'] = json.dumps(per)
            log(f'  {name} {gname}: {accuracy_score(y, p)*100:.2f}% per grup {per}')

        # D. model final pada SELURUH data untuk dipakai
        log(f'  D. Melatih model final {name} pada seluruh {len(y)} rekaman ...'); tf = time.time()
        final = clone(mf).fit(X, y); finals[name] = final
        log(f'  {name} model final selesai ({time.time()-tf:.0f} s)')
        n_par, kb = model_size(final)
        summary[-1].update({'n_param': n_par, 'ukuran_KB': round(kb, 1),
                            'epoch_final': len(final.history_) if name == 'SNN' else None,
                            'epoch_terbaik': final.best_epoch_ if name == 'SNN' else None})
        log(f'  {name} ukuran final: {kb:.1f} KB' + (f' ({n_par} parameter)' if n_par else ''))
        joblib.dump({'model': final, 'gate': gate, 'reject_conf': REJECT_CONF, 'features': feat, 'classes': labels, 'mos': MOS,
                     'skip_rows': SKIP_ROWS, 'median_win': MEDIAN_WIN, 'task': task}, out / f'model_{name}.joblib')
        log(f'  {name} disimpan: {out / f"model_{name}.joblib"}')
        if name == 'SNN':
            h = np.array(final.history_)
            plt.figure(figsize=(6, 4)); plt.plot(h[:, 0], h[:, 1], label='loss latih'); plt.plot(h[:, 0], h[:, 2], label='loss validasi')
            plt.axvline(final.best_epoch_, ls='--', c='gray', label=f'epoch terbaik {final.best_epoch_}')
            plt.xlabel('epoch'); plt.ylabel('cross-entropy'); plt.legend(); plt.title(f'Kurva belajar SNN - {task}')
            plt.tight_layout(); plt.savefig(out / 'snn_learning_curve.png', dpi=200); plt.close()
            log(f'  kurva belajar SNN disimpan (berhenti epoch {len(h)}, terbaik {final.best_epoch_})')
        log(f'  {name} SELESAI dalam {(time.time()-t0)/60:.1f} menit')

    per_sampel.to_csv(out / 'prediksi_test_per_sampel.csv', index=False)
    if task == 'fault':
        try: explain_fault(D, feat, finals, out)
        except Exception as e: log(f'   kontribusi sensor gagal: {type(e).__name__}: {e}')
    for name, r in eval_unseen(task, feat, labels, finals, gate, out).items():
        next(x for x in summary if x['model'] == name).update(r)
    log(f'Prediksi per sampel test disimpan ke {out / "prediksi_test_per_sampel.csv"}')
    info['waktu_total_menit'] = round(sum(r['waktu_s'] for r in summary) / 60, 1)
    (out / 'info_tugas.json').write_text(json.dumps(info, indent=2, default=str))
    S = pd.DataFrame(summary); S.to_csv(out / 'ringkasan_model.csv', index=False)
    log(f'RINGKASAN [{task}] disimpan ke {out / "ringkasan_model.csv"}:')
    print(S[['model', 'cv_acc_mean', 'cv_acc_std', 'train_acc', 'gap_train_val', 'test_acc', 'LOTO_acc', 'LOPO_acc', 'ukuran_KB']].round(2).to_string(index=False))
    return S

# supaya model .joblib bisa dibuka lagi oleh predict.py (pickle merujuk nama modul, bukan __main__)
for _c in (_Spike, _LIFNet, SNNClassifier, NoveltyGate): _c.__module__ = 'DGA_ML_GasFault_Training'

if __name__ == '__main__':
    import sys; sys.modules.setdefault('DGA_ML_GasFault_Training', sys.modules['__main__'])
    try:
        from google.colab import drive; drive.mount('/content/drive')
    except Exception:
        pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try: sys.stdout.reconfigure(line_buffering=True)
    except Exception: pass
    T0 = time.time()
    log(f'Perangkat: {DEVICE} | data: {DATA_ROOT} | hasil: {OUT_DIR}')
    log(f'Konfigurasi: skip {SKIP_ROWS} baris | median filter {MEDIAN_WIN} | test {TEST_SIZE:.0%} | seed {SEED}')
    for ti, t in enumerate(TASKS, 1):
        log(f'######## TUGAS {ti}/{len(TASKS)} ########'); run_task(t)
        log(f'Tugas {t} selesai. Waktu berjalan total {(time.time()-T0)/60:.1f} menit')
    try:
        log('Membuat laporan PDF (dga_report) ...')
        import dga_report; dga_report.build(OUT_DIR); log(f'Laporan PDF selesai: {OUT_DIR / "Laporan_DGA.pdf"}')
    except Exception as e:
        log(f'Laporan PDF gagal dibuat ({e}); jalankan manual: !python dga_report.py')
    log(f'Selesai semua dalam {(time.time()-T0)/60:.1f} menit. Hasil di {OUT_DIR}')
