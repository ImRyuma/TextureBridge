/* The pixel processors of spp_graph.py, which does the same with numpy where this library is missing: spp_pixels.py turns a function into
   instructions that each work on registers of BLOCK pixels, and checks every index in them. Built with strokes.c by build_strokes.py.
   The numbers come from a file and can be anything, even not a number. PIXELS changes with what the function takes. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum { PIXELS = 2, BLOCK = 256, FIELDS = 8 };

typedef union {
    float f[BLOCK];
    int32_t i[BLOCK];
    uint32_t u[BLOCK];
} Register;

typedef struct {
    int64_t height, width, channels;
    int64_t registers, constants; /* the constants are the last registers */
    int64_t count;                /* of instructions: the operation, 4 results, 3 operands */
    int64_t most;                 /* how often a loop may start again */
    int64_t seed;
    const int32_t *code, *result; /* result: the register of each channel */
    const uint32_t *constant;     /* their bits */
    const int64_t *rows, *columns, *depths; /* of each image */
    const float *const *images;
} Program;

/* As the names in spp_pixels.py, in this order. F: numbers, I: whole numbers, B: 0 or 1 */
enum {
    MOVE, SELECT, FADD, FSUB, FMUL, FDIV, FMOD, FMIN, FMAX, FPOW, FATAN, FNEG, FABS, FFLOOR, FCEIL, FCOS, FSIN, PCOS, PSIN, FSQRT, FLOG, FEXP, FEXP2, FLOG2, FMIX,
    FEQ, FNE, FGT, FGE, FLT, FLE, IADD, ISUB, IMUL, IDIV, IMOD, IMIN, IMAX, INEG, IABS, IEQ, INE, IGT, IGE, ILT, ILE, BAND, BOR, BNOT,
    TO_INT, TO_FLOAT, TO_BOOL, RANDOM, NEAREST, SMOOTH, ALL, STOP, AGAIN
};

static double turned(float x) { /* see spp_graph.turned */
    double turns = (double)x * (double)0.15915494309189535f;
    float cut = (float)turns;
    if (fabs((double)cut) > fabs(turns)) cut = nextafterf(cut, 0);
    return 6.283185307179586 * (double)(cut - floorf(cut));
}

/* What compilers do not turn into vectors by themselves: four pixels at once where the processor always can */
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
typedef __m128 Four;
#define FOUR 4
#define LOAD(from) _mm_loadu_ps(from)
#define STORE(to, x) _mm_storeu_ps(to, x)
#define FILL(x) _mm_set1_ps(x)
#define SUB(x, y) _mm_sub_ps(x, y)
#define MUL(x, y) _mm_mul_ps(x, y)
#define DIV(x, y) _mm_div_ps(x, y)

static Four choose(Four test, Four x, Four y) { return _mm_or_ps(_mm_and_ps(test, x), _mm_andnot_ps(test, y)); }
static Four is_zero(Four x) { return _mm_cmpeq_ps(x, _mm_setzero_ps()); }
static Four lowest(Four x, Four y) { return choose(_mm_or_ps(_mm_cmplt_ps(x, y), _mm_cmpunord_ps(x, x)), x, y); }
static Four highest(Four x, Four y) { return choose(_mm_or_ps(_mm_cmpgt_ps(x, y), _mm_cmpunord_ps(x, x)), x, y); }
static Four picked(const int32_t *test, Four x, Four y) {
    return choose(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)test), _mm_setzero_si128())), y, x);
}
static Four root(Four x) { return _mm_sqrt_ps(choose(_mm_cmplt_ps(x, _mm_setzero_ps()), _mm_setzero_ps(), x)); }
static Four floors(Four x) { /* numbers from 2^23 on are whole; the sign of a 0 is kept */
    Four sign = _mm_set1_ps(-0.0f), cut = _mm_cvtepi32_ps(_mm_cvttps_epi32(x));
    cut = _mm_or_ps(_mm_sub_ps(cut, _mm_and_ps(_mm_cmpgt_ps(cut, x), _mm_set1_ps(1))), _mm_and_ps(sign, x));
    return choose(_mm_cmplt_ps(_mm_andnot_ps(sign, x), _mm_set1_ps(8388608.0f)), cut, x);
}
#else
typedef float Four;
#define FOUR 1
#define LOAD(from) (*(from))
#define STORE(to, x) (*(to) = (x))
#define FILL(x) (x)
#define SUB(x, y) ((x) - (y))
#define MUL(x, y) ((x) * (y))
#define DIV(x, y) ((x) / (y))

static int is_zero(Four x) { return x == 0; }
static Four choose(int test, Four x, Four y) { return test ? x : y; }
static Four lowest(Four x, Four y) { return x < y || x != x ? x : y; }
static Four highest(Four x, Four y) { return x > y || x != x ? x : y; }
static Four picked(const int32_t *test, Four x, Four y) { return *test ? x : y; }
static Four root(Four x) { return sqrtf(x < 0 ? 0 : x); }
static Four floors(Four x) { return floorf(x); }
#endif

#define FOURS(value) \
    for (int n = 0; n < BLOCK; n += FOUR) { \
        Four x = LOAD(a->f + n), y = LOAD(b->f + n); \
        (void)y; \
        STORE(to->f + n, value); \
    } \
    break

static int64_t around(float at, int64_t size) { /* the texel of an image that repeats, from a whole number */
    if (!(at > -1e9f && at < 1e9f)) return 0;
    if (!(size & (size - 1))) return (int64_t)at & (size - 1);
    int64_t place = (int64_t)at % size;
    return place < 0 ? place + size : place;
}

/* The whole numbers below x * size + shift, and what is above them */
static void split(const Register *x, float size, float shift, Register *low, Register *rest) {
    for (int n = 0; n < BLOCK; n++) rest->f[n] = x->f[n] * size + shift;
    for (int n = 0; n < BLOCK; n += FOUR) {
        Four at = LOAD(rest->f + n), below = floors(at);
        STORE(low->f + n, below);
        STORE(rest->f + n, SUB(at, below));
    }
}

static void read_nearest(const Program *all, const int32_t *step, Register *r) {
    int64_t image = step[7], rows = all->rows[image], columns = all->columns[image], depth = all->depths[image];
    const float *pixels = all->images[image];
    Register left, top, rest;
    split(r + step[5], (float)columns, 0, &left, &rest);
    split(r + step[6], (float)rows, 0, &top, &rest);
    for (int n = 0; n < BLOCK; n++) {
        const float *texel = pixels + (around(top.f[n], rows) * columns + around(left.f[n], columns)) * depth;
        for (int64_t j = 0; j < depth; j++) r[step[1 + j]].f[n] = texel[j];
    }
}

static void read_smooth(const Program *all, const int32_t *step, Register *r) {
    int64_t image = step[7], rows = all->rows[image], columns = all->columns[image], depth = all->depths[image];
    const float *pixels = all->images[image];
    Register left, top, across, down;
    split(r + step[5], (float)columns, -0.5f, &left, &across);
    split(r + step[6], (float)rows, -0.5f, &top, &down);
    for (int n = 0; n < BLOCK; n++) {
        float fx = across.f[n], fy = down.f[n];
        int64_t x0 = around(left.f[n], columns), x1 = x0 + 1 < columns ? x0 + 1 : 0, y0 = around(top.f[n], rows), y1 = y0 + 1 < rows ? y0 + 1 : 0;
        const float *upper = pixels + y0 * columns * depth, *lower = pixels + y1 * columns * depth;
        for (int64_t j = 0; j < depth; j++)
            r[step[1 + j]].f[n] = (upper[x0 * depth + j] * (1 - fx) + upper[x1 * depth + j] * fx) * (1 - fy) + (lower[x0 * depth + j] * (1 - fx) + lower[x1 * depth + j] * fx) * fy;
    }
}

#define EACH(value) for (int n = 0; n < BLOCK; n++) value; break

static int run(const Program *all, Register *r, uint32_t *state) {
    int64_t again = 0;
    for (int64_t at = 0; at < all->count; at++) {
        const int32_t *step = all->code + at * FIELDS;
        Register *to = r + step[1];
        const Register *a = r + step[5], *b = r + step[6], *c = r + step[7];
        switch (step[0]) {
        case MOVE: EACH(to->u[n] = a->u[n]);
        case SELECT:
            for (int n = 0; n < BLOCK; n += FOUR) STORE(to->f + n, picked(a->i + n, LOAD(b->f + n), LOAD(c->f + n)));
            break;
        case FADD: EACH(to->f[n] = a->f[n] + b->f[n]);
        case FSUB: EACH(to->f[n] = a->f[n] - b->f[n]);
        case FMUL: EACH(to->f[n] = a->f[n] * b->f[n]);
        case FDIV: FOURS(DIV(x, choose(is_zero(y), FILL(1e-20f), y)));
        case FMOD: FOURS(SUB(x, MUL(y, floors(DIV(x, choose(is_zero(y), FILL(1), y))))));
        case FMIN: FOURS(lowest(x, y));
        case FMAX: FOURS(highest(x, y));
        case FPOW: EACH(to->f[n] = a->f[n] > 0 ? powf(fmaxf(a->f[n], 1e-38f), b->f[n]) : 0);
        case FATAN: EACH(to->f[n] = atan2f(a->f[n], b->f[n]));
        case FNEG: EACH(to->f[n] = -a->f[n]);
        case FABS: EACH(to->f[n] = fabsf(a->f[n]));
        case FFLOOR: FOURS(floors(x));
        case FCEIL: EACH(to->f[n] = ceilf(a->f[n]));
        case FCOS: EACH(to->f[n] = (float)cos(turned(a->f[n])));
        case FSIN: EACH(to->f[n] = (float)sin(turned(a->f[n])));
        case PCOS: EACH(to->f[n] = cosf(a->f[n]));
        case PSIN: EACH(to->f[n] = sinf(a->f[n]));
        case FSQRT: FOURS(root(x));
        case FLOG: EACH(to->f[n] = logf(a->f[n] < 1e-38f ? 1e-38f : a->f[n]));
        case FEXP: EACH(to->f[n] = expf(a->f[n]));
        case FEXP2: EACH(to->f[n] = exp2f(a->f[n]));
        case FLOG2: EACH(to->f[n] = log2f(a->f[n] < 1e-38f ? 1e-38f : a->f[n]));
        case FMIX: EACH(to->f[n] = a->f[n] + (b->f[n] - a->f[n]) * c->f[n]);
        case FEQ: EACH(to->i[n] = a->f[n] == b->f[n]);
        case FNE: EACH(to->i[n] = a->f[n] != b->f[n]);
        case FGT: EACH(to->i[n] = a->f[n] > b->f[n]);
        case FGE: EACH(to->i[n] = a->f[n] >= b->f[n]);
        case FLT: EACH(to->i[n] = a->f[n] < b->f[n]);
        case FLE: EACH(to->i[n] = a->f[n] <= b->f[n]);
        case IADD: EACH(to->u[n] = a->u[n] + b->u[n]);
        case ISUB: EACH(to->u[n] = a->u[n] - b->u[n]);
        case IMUL: EACH(to->u[n] = a->u[n] * b->u[n]);
        case IDIV: EACH(to->i[n] = b->i[n] == 0 ? a->i[n] : b->i[n] == -1 ? (int32_t)(0 - a->u[n]) : a->i[n] / b->i[n]);
        case IMOD:
            for (int n = 0; n < BLOCK; n++) {
                int32_t x = a->i[n], y = b->i[n], rest = y == 0 || y == -1 ? 0 : x % y;
                to->i[n] = rest && (rest < 0) != (y < 0) ? rest + y : rest;
            }
            break;
        case IMIN: EACH(to->i[n] = a->i[n] < b->i[n] ? a->i[n] : b->i[n]);
        case IMAX: EACH(to->i[n] = a->i[n] > b->i[n] ? a->i[n] : b->i[n]);
        case INEG: EACH(to->u[n] = 0 - a->u[n]);
        case IABS: EACH(to->u[n] = a->i[n] < 0 ? 0 - a->u[n] : a->u[n]);
        case IEQ: EACH(to->i[n] = a->i[n] == b->i[n]);
        case INE: EACH(to->i[n] = a->i[n] != b->i[n]);
        case IGT: EACH(to->i[n] = a->i[n] > b->i[n]);
        case IGE: EACH(to->i[n] = a->i[n] >= b->i[n]);
        case ILT: EACH(to->i[n] = a->i[n] < b->i[n]);
        case ILE: EACH(to->i[n] = a->i[n] <= b->i[n]);
        case BAND: EACH(to->i[n] = a->i[n] & b->i[n]);
        case BOR: EACH(to->i[n] = a->i[n] | b->i[n]);
        case BNOT: EACH(to->i[n] = !a->i[n]);
        case TO_INT:
            for (int n = 0; n < BLOCK; n += FOUR) STORE(to->f + n, floors(LOAD(a->f + n)));
            for (int n = 0; n < BLOCK; n++) {
                float x = to->f[n];
                to->i[n] = x >= -2147483648.0f && x < 2147483648.0f ? (int32_t)x : INT32_MIN;
            }
            break;
        case TO_FLOAT: EACH(to->f[n] = (float)a->i[n]);
        case TO_BOOL: EACH(to->i[n] = a->i[n] != 0);
        case RANDOM: /* one for the pixels of the operand */
            for (int n = 0; n < BLOCK; n++) {
                if (a->i[n]) state[n] = (0x37573Bu * state[n] + 0xC7C1u) & 0xFFFFFFu;
                to->f[n] = (float)(state[n] >> 1) / 8388608.0f;
            }
            break;
        case NEAREST: read_nearest(all, step, r); break;
        case SMOOTH: read_smooth(all, step, r); break;
        case ALL: EACH(to->i[n] = 1);
        case STOP: { /* a loop ends for the pixels of the second operand, and goes on at the third without any left */
            int32_t left = 0;
            for (int n = 0; n < BLOCK; n++) left |= to->i[n] = a->i[n] & !b->i[n];
            if (!left) at = step[7] - 1;
            break;
        }
        default: /* AGAIN */
            if (++again > all->most) return 0;
            at = step[7] - 1;
        }
    }
    return 1;
}

static uint32_t mixed(uint32_t state, uint32_t part) {
    state += part;
    state += state << 10;
    return state ^ state >> 6;
}

API int64_t pixels_version(void) { return PIXELS; }

/* Computes the rows from `first` to `last` of an image. 0 without memory for it, -1 for a loop that does not end. */
API int64_t run_pixels(const Program *all, float *image, int64_t first, int64_t last) {
    Register *r = malloc((size_t)all->registers * sizeof(Register));
    uint32_t state[BLOCK];
    int64_t found = 1, start = all->registers - all->constants;
    if (!r) return 0;
    for (int64_t i = 0; i < all->constants; i++)
        for (int n = 0; n < BLOCK; n++) r[start + i].u[n] = all->constant[i];
    for (int64_t row = first; row < last && found == 1; row++)
        for (int64_t column = 0; column < all->width && found == 1; column += BLOCK) {
            int64_t length = all->width - column < BLOCK ? all->width - column : BLOCK;
            for (int64_t n = 0; n < BLOCK; n++) {
                r[0].f[n] = ((float)(column + (n < length ? n : 0)) + 0.5f) / (float)all->width;
                r[1].f[n] = ((float)row + 0.5f) / (float)all->height;
                uint32_t mix = mixed(mixed(mixed(0, (uint32_t)all->seed), r[0].u[n]), r[1].u[n]);
                mix += mix << 3;
                mix ^= mix >> 11;
                state[n] = mix + (mix << 15);
            }
            if (!run(all, r, state)) found = -1;
            for (int64_t j = 0; j < all->channels; j++)
                for (int64_t n = 0; n < length; n++) image[(row * all->width + column + n) * all->channels + j] = r[all->result[j]].f[n];
        }
    free(r);
    return found;
}

static int64_t texel(int64_t at, int64_t size, int64_t repeats) {
    if (!repeats) return at < 0 ? 0 : at < size ? at : size - 1;
    at %= size;
    return at < 0 ? at + size : at;
}

/* The rows [first, last) of an image moved down the slopes of the first channel of `by`, of the same size: see spp_graph.node_0e. */
API void warp(const float *image, const float *by, int64_t height, int64_t width, int64_t channels, int64_t depth, float right, float down, int64_t repeats_x, int64_t repeats_y, float *result, int64_t first,
              int64_t last) {
    for (int64_t row = first; row < last; row++) {
        const float *here = by + row * width * depth, *above = by + (row ? row - 1 : height - 1) * width * depth;
        for (int64_t column = 0; column < width; column++, result += channels) {
            float at = here[column * depth];
            float x = (column + 0.5f) / width + (at - here[(column ? column - 1 : width - 1) * depth]) * right, y = (row + 0.5f) / height + (at - above[column * depth]) * down;
            if (!(fabsf(x) < 1e6f && fabsf(y) < 1e6f) || (!repeats_x && !(x >= 0 && x < 1)) || (!repeats_y && !(y >= 0 && y < 1))) {
                for (int64_t i = 0; i < channels; i++) result[i] = 0;
                continue;
            }
            x = x * width - 0.5f, y = y * height - 0.5f;
            float left = floorf(x), top = floorf(y), fx = x - left, fy = y - top;
            int64_t x0 = texel((int64_t)left, width, repeats_x), x1 = texel((int64_t)left + 1, width, repeats_x);
            const float *one = image + texel((int64_t)top, height, repeats_y) * width * channels, *two = image + texel((int64_t)top + 1, height, repeats_y) * width * channels;
            for (int64_t i = 0; i < channels; i++)
                result[i] = (one[x0 * channels + i] * (1 - fx) + one[x1 * channels + i] * fx) * (1 - fy) + (two[x0 * channels + i] * (1 - fx) + two[x1 * channels + i] * fx) * fy;
        }
    }
}

/* The rows [first, last) of a blur by a box of `length` texels in the direction (rows, columns), each -1, 0 or 1: see spp_effects.box_averaged.
   The sum follows the direction. 0: no memory, or numbers that are not finite, which would spread. */
API int64_t average(const float *image, int64_t height, int64_t width, int64_t channels, double length, int64_t rows, int64_t columns, int64_t wrap, float *result, int64_t first, int64_t last) {
    int64_t count = (int64_t)(length / 2 - 0.5), line = width * channels;
    double part = length / 2 - 0.5 - count, *sums = malloc((size_t)line * sizeof *sums), worst = 0;
    if (!sums) return 0;
    if (rows < 0) rows = -rows, columns = -columns; /* the same box, along the rows */
#define AT(row, column) (image + texel(row, height, wrap) * line + texel(column, width, wrap) * channels)
    for (int64_t row = first; row < last; row++, result += line) {
        int64_t from = 0, to = width; /* the columns summed anew */
        if (!rows) {
            to = 1;
        } else if (row > first) { /* the sums of the row before, moved along */
            if (columns > 0) memmove(sums + channels, sums, (size_t)(line - channels) * sizeof *sums), to = 1;
            else if (columns < 0) memmove(sums, sums + channels, (size_t)(line - channels) * sizeof *sums), from = width - 1;
            else to = 0;
        }
        for (int64_t column = from; column < to; column++)
            for (int64_t i = 0; i < channels; i++) {
                double sum = 0;
                for (int64_t step = -count; step <= count; step++) sum += AT(row + step * rows, column + step * columns)[i];
                sums[column * channels + i] = sum;
            }
        const float *in = image + texel(row + count * rows, height, wrap) * line, *out = image + texel(row - (count + 1) * rows, height, wrap) * line;
        const float *before = image + texel(row - (count + 1) * rows, height, wrap) * line, *after = image + texel(row + (count + 1) * rows, height, wrap) * line;
        for (int64_t column = 0; column < width; column++) {
            double *sum = sums + column * channels;
            if (column < from || column >= to) {
                const float *more = in + texel(column + count * columns, width, wrap) * channels, *less = out + texel(column - (count + 1) * columns, width, wrap) * channels;
                for (int64_t i = 0; i < channels; i++) sum[i] = (rows ? sum[i] : sum[i - channels]) + ((double)more[i] - less[i]);
            }
            const float *low = before + texel(column - (count + 1) * columns, width, wrap) * channels, *high = after + texel(column + (count + 1) * columns, width, wrap) * channels;
            for (int64_t i = 0; i < channels; i++) {
                result[column * channels + i] = (float)((sum[i] + part * ((double)low[i] + high[i])) / length);
                worst += sum[i] - sum[i];
            }
        }
    }
#undef AT
    free(sums);
    return worst == 0;
}
