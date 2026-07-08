#include <math.h>

void kernel(float* out, const float* x0, const float* x1, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = (fmaxf((3.5f - x0[i]), 0.0f) * x1[i]);
    }
}