#include <math.h>

void kernel(float* out, const float* x0, const float* x1, const float* x2, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = fmaxf(((((x0[i] * 2.0f) + (x1[i] / 3.0f)) - (x2[i] * 4.0f)) + 1.0f), 0.0f);
    }
}