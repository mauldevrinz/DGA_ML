import argparse, itertools, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import LedoitWolf
from sklearn.metrics import accuracy_score, f1_score

SEED, REJECT, SAT_MV, FLAT = 42, 0.65, 3050, 0.01
UJI_GAS = ['SP25_PWM50', 'SP30_PWM100', 'SP40_PWM20', 'SP50_PWM70']
GRID = {'SNN': {'hidden': [8, 16, 32], 'layers': [1, 2], 'steps': [4, 8]},
        'RF':  {'n_estimators': [50, 100], 'max_depth': [6, 10]},
        'SVM': {'C': [1, 10, 100], 'gamma': ['scale', 0.01]}}
UKURAN = {'SNN': lambda p: (p['layers'] * p['hidden'], p['steps']),
          'RF':  lambda p: p['n_estimators'] * 2 ** p['max_depth'],
          'SVM': lambda p: (p['C'], str(p['gamma']))}

def pilih_kanal(D):
    keep = []
    for i in range(14):
        p5, p50, p95 = D[f'S{i}'].quantile([.05, .5, .95])
        if p5 < SAT_MV and (p95 - p5) / (abs(p50) + 1e-6) >= FLAT:
            keep.append(i)
    return [f'S{i}' for i in keep] + [f'R{i}' for i in keep]

def softmax(a):
    a = a - a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)

def latih_snn(X, y, p, n_kelas, epochs, Xv=None, yv=None):
    import torch
    torch.manual_seed(SEED)
    class Spike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, v):
            ctx.save_for_backward(v); return (v >= 0).float()
        @staticmethod
        def backward(ctx, g):
            (v,) = ctx.saved_tensors; return g / (1 + 10 * v.abs()) ** 2
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            n = [X.shape[1]] + [p['hidden']] * p['layers']
            s.fc = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(n[:-1], n[1:]))
            s.out = torch.nn.Linear(p['hidden'], n_kelas); s.drop = torch.nn.Dropout(0.1)
        def forward(s, x):
            m = [0] * len(s.fc); rate = 0
            for _ in range(p['steps']):
                h = x
                for j, fc in enumerate(s.fc):
                    pre = 0.9 * m[j] + fc(h if j == 0 else s.drop(h))
                    h = Spike.apply(pre - 1.0); m[j] = pre - h
                rate = rate + h
            return s.out(s.drop(rate / p['steps']))
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
    loss = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    best, best_ep, wait = 1e9, epochs, 0
    for ep in range(1, epochs + 1):
        net.train(); perm = torch.randperm(len(yt))
        for s in range(0, len(yt), 128):
            ix = perm[s:s + 128]; opt.zero_grad()
            loss(net(Xt[ix] + 0.05 * torch.randn_like(Xt[ix])), yt[ix]).backward(); opt.step()
        if Xv is None: continue
        net.eval()
        with torch.no_grad():
            vl = loss(net(torch.tensor(Xv, dtype=torch.float32)), torch.tensor(yv)).item()
        if vl < best - 1e-4: best, best_ep, wait = vl, ep, 0
        else:
            wait += 1
            if wait >= 25: break
    return net.eval(), best_ep

def fit(nama, p, D, y, g, n_kelas, epochs=None):
    cols = pilih_kanal(D); sc = StandardScaler().fit(D[cols].values)
    X = sc.transform(D[cols].values); info = {'fitur': cols, 'scaler': sc}
    if nama == 'RF':
        m = RandomForestClassifier(random_state=SEED, **p).fit(D[cols].values, y)
        skor = lambda T: m.predict_proba(T[cols].values)
    elif nama == 'SVM':
        m = SVC(kernel='rbf', **p).fit(X, y)
        skor = lambda T: m.decision_function(sc.transform(T[cols].values))
    else:
        import torch
        if epochs is None:
            a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(X, y, g))
            sc2 = StandardScaler().fit(D[cols].values[a]); sc = sc2; info['scaler'] = sc
            X = sc.transform(D[cols].values)
            m, ep = latih_snn(X[a], y[a], p, n_kelas, 300, X[b], y[b]); info['epoch'] = ep
        else:
            m, _ = latih_snn(X, y, p, n_kelas, epochs); info['epoch'] = epochs
        def skor(T):
            with torch.no_grad():
                return m(torch.tensor(sc.transform(T[cols].values), dtype=torch.float32)).numpy()
    info['model'] = m
    return skor, info

def nll(P, y): return -np.log(P[np.arange(len(y)), y] + 1e-12).mean()

def tuning(nama, D, y, g, n_kelas):
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(D, y, g))
    hasil = []
    for vals in itertools.product(*GRID[nama].values()):
        p = dict(zip(GRID[nama], vals)); f1, eps, oof = [], [], None
        for a, b in inner:
            skor, info = fit(nama, p, D.iloc[a], y[a], g[a], n_kelas)
            s = skor(D.iloc[b]); f1.append(f1_score(y[b], s.argmax(1), average='macro'))
            if oof is None: oof = np.zeros((len(y), s.shape[1]))
            oof[b] = s; eps.append(info.get('epoch', 0))
        hasil.append((p, np.mean(f1), np.std(f1, ddof=1), int(np.median(eps)), oof))
    top = max(hasil, key=lambda h: h[1])
    p, _, _, ep, oof = min((h for h in hasil if h[1] >= top[1] - top[2] / np.sqrt(3)),
                           key=lambda h: UKURAN[nama](h[0]))
    skor, info = fit(nama, p, D, y, g, n_kelas, epochs=ep if nama == 'SNN' else None)
    info.update(params=p)
    if nama == 'SNN':
        Ts = np.arange(0.05, 5.001, 0.01)
        T = float(Ts[np.argmin([nll(softmax(oof / t), y) for t in Ts])]); info['suhu'] = T
        return lambda Z: softmax(skor(Z) / T), info
    if nama == 'SVM':
        cal = LogisticRegression(max_iter=3000).fit(oof, y); info['kalibrator'] = cal
        return lambda Z: cal.predict_proba(skor(Z)), info
    return skor, info

def gerbang(Dtr, g, cols):
    s = [c for c in cols if c[0] == 'S']
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(Dtr, groups=g))
    sc = StandardScaler().fit(Dtr[s].values[a]); cov = LedoitWolf().fit(sc.transform(Dtr[s].values[a]))
    jarak = lambda T: np.sqrt(cov.mahalanobis(sc.transform(T[s].values)))
    return jarak, float(np.percentile(jarak(Dtr.iloc[b]), 95))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['fault', 'gas'], default='fault')
    ap.add_argument('--models', nargs='+', default=['SNN', 'RF', 'SVM'])
    ap.add_argument('--data', default='fpga/hasil_training')
    ap.add_argument('--out', default='hasil_laporan')
    ap.add_argument('--tanpa-cv', action='store_true', help='hanya uji terkunci (lebih cepat)')
    ap.add_argument('--loto-lopo', action='store_true', help='uji sisih satu suhu dan satu PWM (data pengembangan)')
    a = ap.parse_args()
    D = pd.read_csv(Path(a.data) / f'cache_fitur_{a.task}.csv')
    kelas = sorted(D.cls.unique()); y = D.cls.map(kelas.index).values; g = D.cond.values
    if a.task == 'gas':
        ite = np.flatnonzero(D.cond.isin(UJI_GAS)); itr = np.flatnonzero(~D.cond.isin(UJI_GAS))
    else:
        itr, ite = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(D, y, g))
    print(f'{a.task}: total {len(D)} | pengembangan {len(itr)} | uji {len(ite)}')
    out = Path(a.out) / a.task; out.mkdir(parents=True, exist_ok=True)
    for nama in a.models:
        if not a.tanpa_cv:
            pred = np.zeros(len(D), int)
            for k, (i, j) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                                       .split(D.iloc[itr], y[itr], g[itr]), 1):
                f, _ = tuning(nama, D.iloc[itr[i]], y[itr[i]], g[itr[i]], len(kelas))
                pred[itr[j]] = f(D.iloc[itr[j]]).argmax(1); print(f'  {nama} outer {k}/5 selesai')
            print(f'{nama} CV gabungan: {accuracy_score(y[itr], pred[itr]) * 100:.2f}%')
        if a.loto_lopo:
            for judul, kol in [('LOTO', 'sp'), ('LOPO', 'pwm')]:
                pred = np.zeros(len(D), int); nilai = D[kol].values
                for v in np.unique(nilai[itr]):
                    i, j = itr[nilai[itr] != v], itr[nilai[itr] == v]
                    f, _ = tuning(nama, D.iloc[i], y[i], g[i], len(kelas))
                    pred[j] = f(D.iloc[j]).argmax(1)
                    print(f'  {nama} {judul} {kol}={v}: {accuracy_score(y[j], pred[j]) * 100:.1f}% (n={len(j)})')
                print(f'{nama} {judul} gabungan: {accuracy_score(y[itr], pred[itr]) * 100:.1f}%')
        f, info = tuning(nama, D.iloc[itr], y[itr], g[itr], len(kelas))
        P = f(D.iloc[ite]); benar = P.argmax(1) == y[ite]
        jarak, tau = gerbang(D.iloc[itr], g[itr], info['fitur'])
        dalam = jarak(D.iloc[ite]) <= tau; label = dalam & (P.max(1) >= REJECT)
        ringkas = {'uji_benar': int(benar.sum()), 'uji_n': len(ite), 'params': info['params'],
                   'fitur': len(info['fitur']), 'suhu': info.get('suhu'), 'epoch': info.get('epoch'),
                   'ambang_jarak': tau, 'di_luar_acuan': int((~dalam).sum()),
                   'ukur_ulang': int((dalam & ~label).sum()), 'benar_dari_berlabel': f'{int(benar[label].sum())}/{int(label.sum())}'}
        print(nama, json.dumps(ringkas))
        (out / f'{nama}.json').write_text(json.dumps(ringkas, indent=2))
        joblib.dump({'model': info['model'], 'scaler': info['scaler'], 'fitur': info['fitur'], 'kelas': kelas,
                     'suhu': info.get('suhu'), 'kalibrator': info.get('kalibrator')}
                    if nama != 'SNN' else
                    {'state_dict': info['model'].state_dict(), 'scaler': info['scaler'], 'fitur': info['fitur'],
                     'kelas': kelas, 'suhu': info['suhu'], 'params': info['params']}, out / f'{nama}.joblib')