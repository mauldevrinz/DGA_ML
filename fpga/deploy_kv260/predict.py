# -*- coding: utf-8 -*-
"""
Prediksi dengan model hasil DGA_ML_GasFault_Training.py
=======================================================
Contoh (Colab, data unseen langsung dari folder Google Drive):
  !python predict.py --model all --dir /content/drive/MyDrive/Project_DGA/data/Unseen/T1 --output hasil_training/prediksi_unseen_T1.csv
  !python predict.py --task gas --csv rekaman.csv --model Ensemble

Membaca CSV atau XLSX (sheet "Data"), menghitung fitur yang sama persis dengan saat training,
lalu menyimpan prediksi + probabilitas tiap kelas ke CSV (per rekaman dan per sesi).

Keputusan akhir (kolom hasil_<model>):
  TIDAK DIKENAL     -> pola di luar data latih (novelty gate), mis. minyak non-trafo
  PERLU UKUR ULANG  -> keyakinan model < 70%
  N / D1 / T1 ...   -> kelas prediksi
Untuk --task fault (model pertama di --model, utamanya SNN) juga dihitung:
  kontribusi sensor  -> turunnya keyakinan (%) bila sensor dinetralkan ke rata-rata data latih
  indikasi gas kunci -> keyakinan (%) tiap gas kunci IEC 60599 = probabilitas kelas yang diwakili gas itu
                        (H2, C2H2 <- D1; CH4, C2H4 <- T1; tanpa gas fault <- N). Bukan kadar ppm.
  kode IEC 60599     -> arti kelas hasil prediksi menurut tabel kode gangguan (gas kunci yang diwakili kelas itu)
Kontribusi sensor menjelaskan dasar keputusan model; alat ini tidak mengukur kadar gas (ppm).
Pada --task fault, model yang tersedia di subfolder gas juga memprediksi kelas gas
per rekaman dan per sesi untuk setiap algoritme yang dipilih (kolom hasil_gas_<model>).
Siklus pemanasan (cycle_01) tidak dibuang otomatis: keluarkan manual bila perlu.
"""
import argparse, re, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import DGA_ML_GasFault_Training as T          # kelas SNN + fungsi fitur yang sama dengan training

# Model SNN yang dilatih di GPU tetap bisa dimuat di runtime CPU
import torch
if not torch.cuda.is_available():
    _torch_load = torch.load
    def _load_cpu(*args, **kw):
        kw['map_location'] = 'cpu'
        return _torch_load(*args, **kw)
    torch.load = _load_cpu

MODELS = ['SNN', 'RF', 'SVM', 'Ridge', 'Ensemble']

# Arti kelas menurut tabel kode gangguan IEC 60599
IEC_DESC = {'N': 'Normal: semua konsentrasi gas dalam batas normal',
            'D1': 'Low Energy Discharge: H2 dan C2H2 dominan',
            'T1': 'Thermal Fault < 700 C: CH4 dan C2H4 meningkat, C2H2 sangat kecil'}

# Gas kunci tiap kelas (Tabel kode gangguan IEC 60599)
GAS_KEY = {'H2': 'D1', 'C2H2': 'D1', 'CH4': 'T1', 'C2H4': 'T1', 'tanpa gas fault': 'N'}

def gas_indication(prob):
    """prob: DataFrame probabilitas kelas (kolom N/D1/T1, 0-1). Kembalikan keyakinan (%) tiap gas kunci."""
    return pd.DataFrame({g: prob[c] * 100 if c in prob else 0.0 for g, c in GAS_KEY.items()}, index=prob.index).round(1)

def read_record(path):
    if path.suffix.lower() in ('.xlsx', '.xls'):
        xl = pd.ExcelFile(path)
        return pd.read_excel(xl, sheet_name='Data' if 'Data' in xl.sheet_names else 0)
    return pd.read_csv(path)

def sensor_patterns(reference, features, sessions, channels):
    """Bandingkan respons relatif per sesi dengan rentang empiris tiap kelas gas."""
    classes = T.TASKS['gas']['classes']
    reference = reference[reference.cls.isin(classes)]
    bounds = reference.groupby('cls')[channels].quantile([0.1, 0.5, 0.9])
    rows = []
    sensor_rows = []
    for session, observed in features[channels].groupby(sessions).median().iterrows():
        indications = {col: [] for col in channels}
        for gas in classes:
            if gas not in bounds.index.get_level_values(0):
                continue
            low, center, high = (bounds.loc[(gas, q)] for q in (0.1, 0.5, 0.9))
            valid = observed.notna() & low.notna() & high.notna()
            match = valid & observed.between(low, high)
            dists = [
                abs(float(observed[col]) - float(center[col])) / max(float(high[col]) - float(low[col]), 1e-6)
                for col in valid.index[valid]
            ]
            sim_score = round(100.0 * float(np.exp(-np.mean(dists))), 1) if dists else np.nan
            support = []
            count = None
            comparable = 0
            if gas != 'AIR' and 'AIR' in bounds.index.get_level_values(0):
                air_low, air_high = (bounds.loc[('AIR', q)] for q in (0.1, 0.9))
                above = (center > air_high) & (observed > air_high)
                below = (center < air_low) & (observed < air_low)
                for col in match.index[match & (above | below)]:
                    indications[col].append(gas)
                    support.append(f'{T.SENSOR[int(col[1:])]} (R={observed[col]:+.1%})')
                comparable = int((valid & air_low.notna() & air_high.notna()).sum())
                if comparable:
                    count = len(support)
            rows.append({'sesi': session, 'kelas': gas, 'sensor_cocok': int(match.sum()),
                         'sensor_valid': int(valid.sum()), 'cocok_pct': round(100 * match.sum() / valid.sum(), 1) if valid.any() else np.nan,
                         'pattern_similarity_score': sim_score,
                         'jumlah_pendukung_vs_AIR': count, 'kanal_pembanding_valid': comparable,
                         'dukungan_sensor_pct': round(100 * count / comparable, 1) if comparable else np.nan,
                         'sensor_pendukung_vs_AIR': ', '.join(support) or '-'})
        for col, gases in indications.items():
            sensor_rows.append({'sesi': session, 'sensor': T.SENSOR[int(col[1:])],
                                'respons_pct': round(100 * observed[col], 2),
                                'indikasi_pola_gas': ', '.join(gases) or '-'})
    return pd.DataFrame(rows), pd.DataFrame(sensor_rows)

def ringkas_acuan(fault, counts):
    if fault == 'N':
        return 'Tidak berlaku untuk N (acuan AIR)', None
    targets = [gas for gas, label in GAS_KEY.items() if label == fault]
    if not targets:
        return 'Belum dinilai: keputusan fault belum pasti', None
    if any(pd.isna(counts.get(gas)) for gas in targets):
        return 'Belum dinilai: data pembanding tidak cukup', None
    supported = [gas for gas in targets if counts[gas] > 0]
    status = ('Semua pola acuan terdukung' if len(supported) == len(targets)
              else 'Sebagian pola acuan terdukung' if supported else 'Belum ada pola acuan terdukung')
    return status, f'{len(supported)}/{len(targets)} ({", ".join(supported) or "-"})'

def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--csv', help='satu berkas CSV/XLSX'); src.add_argument('--dir', help='folder (rekursif)')
    ap.add_argument('--task', choices=['gas', 'fault'], default='fault', help='default fault')
    ap.add_argument('--model', choices=MODELS + ['all'], default='SNN')
    ap.add_argument('--model-dir', default=str(T.OUT_DIR), help='folder hasil training')
    ap.add_argument('--output', default=None)
    a = ap.parse_args()

    files = [Path(a.csv)] if a.csv else sorted(p for p in Path(a.dir).rglob('*')
                                                if p.suffix.lower() in ('.csv', '.xlsx', '.xls') and not p.name.startswith('~$'))
    names = MODELS if a.model == 'all' else [a.model]
    bundles = {n: joblib.load(Path(a.model_dir) / a.task / f'model_{n}.joblib') for n in names}
    if a.task == 'fault':
        for n in names:
            gas_path = Path(a.model_dir) / 'gas' / f'model_{n}.joblib'
            if gas_path.is_file():
                bundles[f'gas_{n}'] = joblib.load(gas_path)
            else:
                print(f'Prediksi gas [{n}] dilewati: {gas_path} tidak ditemukan.')

    rows, X = [], []
    for f in files:
        try:
            df = read_record(f)
        except Exception as e:
            print(f'LEWATI {f.name}: gagal dibaca ({e})'); continue
        miss = [c for c in T.MOS if c not in df.columns]
        if miss: print(f'LEWATI {f.name}: kolom {miss[:3]} tidak ada'); continue
        note = []
        if len(df) < T.MIN_ROWS: note.append(f'pendek {len(df)} baris')
        if (df[T.MOS] < 0).any().any(): note.append('MOS negatif')
        sp = re.search(r'SP(\d+)C|[\\/](\d{2})[\\/]|_(\d{2})c_', str(f), re.I)
        pwm = re.search(r'pwm(\d+)', str(f), re.I)
        rows.append({'file': str(f), 'sesi': T.session_key(f.name), 'sp': next((g for g in sp.groups() if g), None) if sp else None,
                     'pwm': pwm.group(1) if pwm else None, 'catatan': '; '.join(note)})
        X.append(T.extract_features(df))
    if not rows: print('Tidak ada berkas yang bisa diprediksi.'); return

    out = pd.DataFrame(rows)
    multi = out.sesi.map(out.sesi.value_counts()) > 1
    c1 = out.file.str.contains('cycle_01') & multi
    out.loc[c1, 'catatan'] = out.loc[c1, 'catatan'].map(lambda t: '; '.join(x for x in [t, 'siklus pertama (mungkin pemanasan)'] if x))
    F = pd.DataFrame(X)
    gas_scores = {}
    for n, b in bundles.items():
        Xm = F[b['features']].values; m = b['model']
        pred, conf, dist, status, final = T.decide(m, Xm, b.get('gate'), F, b.get('reject_conf', T.REJECT_CONF))
        out[f'pred_{n}'] = pred; out[f'conf_{n}'] = conf.round(4); out[f'hasil_{n}'] = final
        if hasattr(m, 'predict_proba'):
            probabilities = m.predict_proba(Xm)
            for k, c in enumerate(m.classes_): out[f'p_{n}_{c}'] = probabilities[:, k].round(4)
        if a.task == 'gas' or n.startswith('gas_'):
            classes = list(m.classes_)
            if hasattr(m, 'predict_proba'):
                scores = pd.DataFrame(probabilities, columns=classes)
                metric = 'probabilitas'
            else:
                scores = pd.get_dummies(pd.Series(pred)).reindex(columns=classes, fill_value=0)
                metric = 'suara siklus'
            gas_scores[n] = (scores.groupby(out.sesi).mean().mul(100).round(2), metric)
        if b.get('gate') is not None:
            suffix = f'_{n}' if n.startswith('gas_') else ''
            out[f'jarak_gate{suffix}'] = dist.round(2)
            out[f'ambang_gate{suffix}'] = round(b['gate'].threshold_, 2)

    # kontribusi sensor + gas dominan + IEC 60599 (model pertama, utamanya SNN)
    C = None; cn = names[0]; cb = bundles[cn]
    cache = Path(a.model_dir) / f'cache_fitur_{a.task}.csv'
    if a.task == 'fault' and hasattr(cb['model'], 'predict_proba') and cache.exists():
        Dc = pd.read_csv(cache); feats = cb['features']; scol = [c for c in feats if c.startswith('S')]
        C = T.sensor_contrib(cb['model'], F[feats].values, feats, Dc[feats].mean().values)
        top = C.apply(lambda r: r.sort_values(ascending=False).index[:3].tolist(), axis=1)
        out[f'sensor_dominan_{cn}'] = [', '.join(f'{t} ({C.loc[i, t]:.0f}%)' for t in tt) for i, tt in top.items()]
        for c in C.columns: out[f'kontrib_{c}_%'] = C[c].round(1).values
    elif a.task == 'fault' and not cache.exists():
        print(f'(kontribusi sensor dilewati: {cache} tidak ada)')

    out['kode_IEC'] = [IEC_DESC.get(h, '-') for h in out[f'hasil_{cn}']]
    G = None
    pcols = {c: f'p_{cn}_{c}' for c in ('N', 'D1', 'T1') if f'p_{cn}_{c}' in out}
    if a.task == 'fault' and pcols:
        G = gas_indication(pd.DataFrame({c: out[v] for c, v in pcols.items()}))
        G[out[f'hasil_{cn}'] == 'TIDAK DIKENAL'] = np.nan     # minyak asing: tidak ada interpretasi gas
        for g in G.columns: out[f'gas_{g}_%'] = G[g].values

    path = Path(a.output) if a.output else Path(a.model_dir) / f'prediksi_{a.task}_{a.model}.csv'
    out.to_csv(path, index=False)

    # keputusan per sesi (rata-rata semua siklus dalam satu sesi ukur)
    ses_rows = {}
    for n, b in bundles.items():
        res = T.decide_sessions(b['model'], F[b['features']].values, out.sesi.values, b.get('gate'), F,
                                b.get('reject_conf', T.REJECT_CONF))
        for k, v in res.items():
            d = ses_rows.setdefault(k, {'sesi': k, 'n_siklus': v['n_siklus'], 'jarak_median': v['jarak_median']})
            d.update({f'hasil_{n}': v['hasil'], f'conf_{n}': v['conf']})
    for k in ses_rows: ses_rows[k]['kode_IEC'] = IEC_DESC.get(ses_rows[k][f'hasil_{cn}'], '-')
    if G is not None:
        for k, g in G.groupby(out.sesi.values).mean().round(1).iterrows():
            if ses_rows[k][f'hasil_{cn}'] != 'TIDAK DIKENAL':
                ses_rows[k].update({f'gas_{c}_%': v for c, v in g.items()})
    S = pd.DataFrame(ses_rows.values())
    for n, (scores, metric) in gas_scores.items():
        for c in scores:
            S[f'{metric.replace(" ", "_")}_{n}_{c}_pct'] = S.sesi.map(scores[c])
    spath = path.with_name(path.stem + '_sesi.csv')

    gas_bundle = next((b for n, b in bundles.items() if a.task == 'gas' or n.startswith('gas_')), None)
    gas_cache = Path(a.model_dir) / 'cache_fitur_gas.csv'
    if gas_bundle and gas_cache.is_file():
        channels = [c for c in gas_bundle['features'] if re.fullmatch(r'R\d+', c)]
        patterns, sensor_detail = sensor_patterns(pd.read_csv(gas_cache), F, out.sesi, channels)
        pattern_path = path.with_name(path.stem + '_pola_sensor.csv')
        patterns.to_csv(pattern_path, index=False)
        print(f'\n=== KEMIRIPAN POLA SENSOR (persen kanal dalam rentang P10-P90 kelas latih) -> {pattern_path} ===')
        print(patterns.to_string(index=False))
        detail_path = path.with_name(path.stem + '_indikasi_per_sensor.csv')
        sensor_detail.to_csv(detail_path, index=False)
        print(f'\n=== INDIKASI POLA GAS PER SENSOR (acuan AIR) -> {detail_path} ===')
        for session, detail in sensor_detail.groupby('sesi'):
            print(session)
            print(detail.drop(columns='sesi').to_string(index=False))
            counts = patterns.loc[(patterns.sesi == session) & (patterns.kelas != 'AIR')]
            for row in counts.itertuples():
                if pd.isna(row.jumlah_pendukung_vs_AIR):
                    print(f'  {row.kelas}: data pembanding tidak cukup')
                else:
                    print(f'  {row.kelas}: {int(row.jumlah_pendukung_vs_AIR)}/{row.kanal_pembanding_valid} kanal pendukung ({row.dukungan_sensor_pct:.1f}%)')
                S.loc[S.sesi == session, f'dukungan_sensor_{row.kelas}_pct'] = row.dukungan_sensor_pct
            if a.task == 'fault':
                fault = ses_rows[session][f'hasil_{cn}']
                status, coverage = ringkas_acuan(fault, counts.set_index('kelas').jumlah_pendukung_vs_AIR)
                S.loc[S.sesi == session, f'kesesuaian_pola_{cn}'] = status
                S.loc[S.sesi == session, f'cakupan_pola_{cn}'] = coverage
                confidence = ses_rows[session][f'conf_{cn}']
                print(f'  Fault [{cn}]: {fault} | skor sesi {confidence:.1f}% | {status}'
                      + (f' | {coverage}' if coverage else ''))
    else:
        print(f'Pola sensor dilewati: perlu model gas dan {gas_cache}.')
    S.to_csv(spath, index=False)

    print(f'{len(out)} rekaman diprediksi -> {path}')
    if gas_scores:
        print('\n=== SKOR SETIAP KELAS GAS PER SESI ===')
        for n, (scores, metric) in gas_scores.items():
            print(f'[{n.removeprefix("gas_")}] {metric} (%)')
            print(scores.join(S.set_index('sesi')[f'hasil_{n}']).to_string())
    for n in names:
        print(f'\n[{n}] keputusan akhir:'); print(out[f'hasil_{n}'].value_counts().to_string())
        print(f'   keyakinan rata-rata {out[f"conf_{n}"].mean()*100:.1f}% (min {out[f"conf_{n}"].min()*100:.1f}%)')
        if out.sp.notna().any(): print(pd.crosstab(out.sp, out[f'hasil_{n}']).to_string())
    if C is not None:
        print(f'\n=== KONTRIBUSI SENSOR [{cn}] (turunnya keyakinan bila sensor dinetralkan, rata-rata %) ===')
        tab = C.groupby(out[f'pred_{cn}'].values).mean().T.round(1)
        tab.insert(0, 'gas sasaran', [T.GAS_OF.get(i, '') for i in tab.index])
        print(tab.sort_values(tab.columns[1], ascending=False).to_string())
    if G is not None:
        print(f'\n=== INDIKASI GAS KUNCI IEC 60599 [{cn}] (keyakinan %, dari probabilitas kelas; bukan kadar ppm) ===')
        for k, g in G.groupby(out.sesi.values).mean().iterrows():
            if ses_rows[k][f'hasil_{cn}'] == 'TIDAK DIKENAL' or g.isna().all(): continue
            print(f'   {k}: ' + ', '.join(f'{c} {v:.1f}%' for c, v in g.sort_values(ascending=False).items()))
    print(f'\n=== KEPUTUSAN PER SESI ({len(S)} sesi) -> {spath} ===')
    for n in names:
        print(f'[{n}] ' + ', '.join(f'{k}: {v}' for k, v in S[f'hasil_{n}'].value_counts().items()))
    show = ['sesi', 'n_siklus'] + [f'hasil_{n}' for n in names] + [f'conf_{n}' for n in names] \
        + ['kode_IEC']
    with pd.option_context('display.width', 250, 'display.max_columns', 60):
        rej = S[f'hasil_{cn}'] == 'TIDAK DIKENAL'
        if (~rej).any(): print(S.loc[~rej, [c for c in show if c in S.columns]].to_string(index=False))
        if rej.any(): print(f'(+ {int(rej.sum())} sesi TIDAK DIKENAL oleh {cn}; detail di {spath.name})')
    if out.catatan.str.len().gt(0).any():
        print('\nCATATAN data:'); print(out.loc[out.catatan != '', ['file', 'catatan']].to_string(index=False))

if __name__ == '__main__':
    main()
