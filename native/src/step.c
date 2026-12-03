/* CFModel v1 row-vector inference for tensors validated by the host loader.
 * Caller supplies disjoint state, next-state and logits buffers. No allocation.
 * Mode identifiers follow confluence.portable.MODES. Requires IEEE binary32.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef struct {
    const unsigned char *data;
    int mode, rows, cols;
} Tensor;

static float binary32(const unsigned char *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static float binary16(const unsigned char *p) {
    unsigned u = (unsigned)p[0] | ((unsigned)p[1] << 8);
    int exp = (u >> 10) & 31, frac = u & 1023;
    float val = exp ? ldexpf((float)(1024+frac), exp-25) : ldexpf((float)frac,-24);
    return (u >> 15) ? -val : val;
}

static float weight(const Tensor *t, int i) {
    int n = t->rows*t->cols;
    int group, scales, q;
    const unsigned char *p;
    switch (t->mode) {
    case 0: return 0;
    case 5: return binary16(t->data + 2*i);
    case 6: return binary32(t->data + 4*i);
    default:
        group = t->mode == 2 ? t->cols : t->mode == 3 ? 32 : n;
        scales = (n + group - 1)/group;
        p = t->data + 4*scales;
        if (t->mode == 4) {
            q = p[i];
            if (q >= 128) q -= 256;
        } else {
            q = (p[i/2] >> (4*(i%2))) & 15;
            if (q >= 8) q -= 16;
        }
        return binary32(t->data + 4*(i/group)) * (float)q;
    }
}

API void confluence_step(const Tensor *w, const float *x, const float *h,
                         float *next, float *logits) {
    int inputs = w[0].rows, hidden = w[0].cols, outputs = w[3].cols;
    for (int j=0; j<hidden; ++j) {
        float input_sum=0, state_sum=0;
        for (int i=0; i<inputs; ++i) input_sum += x[i]*weight(w,i*hidden+j);
        for (int i=0; i<hidden; ++i) state_sum += h[i]*weight(w+1,i*hidden+j);
        next[j] = tanhf(input_sum + state_sum + weight(w+2,j));
    }
    for (int j=0; j<outputs; ++j) {
        float sum=0;
        for (int i=0; i<hidden; ++i) sum += next[i]*weight(w+3,i*outputs+j);
        logits[j] = sum+weight(w+4,j);
    }
}

