// Dibuat otomatis oleh export_dga_hls.py. Ekstraksi fitur di PS, identik dengan extract_features() Python.
#pragma once
#define DGA_N_MOS 14
#define DGA_SKIP_ROWS 10
#define DGA_MEDIAN_WIN 5
#define DGA_N_FEAT (2 * DGA_N_MOS)
/* mos: buffer baris-mayor [n_rows][DGA_N_MOS] dalam mV. feat: S0..S13 lalu R0..R13. Kembali -1 bila data kurang. */
int dga_extract_features(const float *mos, int n_rows, float feat[DGA_N_FEAT]);
