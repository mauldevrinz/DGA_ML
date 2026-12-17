#include <math.h>
#include <stdlib.h>
#include "dga_ps_features.h"
static int imax(int a, int b) { return a > b ? a : b; }
static int imin(int a, int b) { return a < b ? a : b; }
static int cmpf(const void *a, const void *b) { float d = *(const float *)a - *(const float *)b; return (d > 0) - (d < 0); }
/* Median filter terpusat, sama dengan pandas rolling(W, center=True, min_periods=1).median(). */
static float med_at(const float *x, int n, int r, int c) {
    float w[DGA_MEDIAN_WIN]; int h = DGA_MEDIAN_WIN / 2, k = 0;
    for (int i = imax(0, r - h); i <= imin(n - 1, r + h); i++) w[k++] = x[i * DGA_N_MOS + c];
    qsort(w, k, sizeof(float), cmpf);
    return (k % 2) ? w[k / 2] : 0.5f * (w[k / 2 - 1] + w[k / 2]);
}
int dga_extract_features(const float *mos, int n_rows, float feat[DGA_N_FEAT]) {
    const float *x = mos + DGA_SKIP_ROWS * DGA_N_MOS;
    int n = n_rows - DGA_SKIP_ROWS;
    if (n < 10) return -1;
    int nb = imax(3, n / 10), ns = imax(3, n * 3 / 10);
    for (int c = 0; c < DGA_N_MOS; c++) {
        double b = 0, s = 0;
        for (int r = 0; r < nb; r++) b += (DGA_MEDIAN_WIN > 1) ? med_at(x, n, r, c) : x[r * DGA_N_MOS + c];
        for (int r = n - ns; r < n; r++) s += (DGA_MEDIAN_WIN > 1) ? med_at(x, n, r, c) : x[r * DGA_N_MOS + c];
        b /= nb; s /= ns;
        feat[c] = (float)s;
        feat[DGA_N_MOS + c] = (float)((s - b) / (fabs(b) + 1e-6));
    }
    return 0;
}
