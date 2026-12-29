/* The slow part of spp_fxmap.py, which does the same with numpy where this library is missing: patterns put on an image, some rows at a time.
   Built with strokes.c by build_strokes.py. The boxes and the numbers that are indexes are made and checked by spp_fxmap.py; places, sizes
   and values come from a file and can be anything, even not a number. PATTERNS changes with what the function takes. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum { PATTERNS = 4, CELLS = 64, LEVELS = 32, OFTEN = 32 };
enum { ADD, HIGHEST, OVER };

typedef struct {
    int64_t height, width, channels, mode;
    int64_t count, kind;     /* the shape, or -1 for an image */
    int64_t repeats_x, repeats_y;
    double frame_x, frame_y; /* how much of the plane the image shows */
    const double *middles;   /* of each pattern, as these */
    const int64_t *boxes;    /* left, top, right, bottom in pixels, before they repeat */
    const float *halves, *turns, *parameters, *values; /* turns: cosine and sine; values: one for each channel */
    const int32_t *chosen;   /* which image */
    int64_t depth;           /* the channels of the images */
    const int64_t *rows, *columns, *starts;
    const float *pixels;
    const float *bounds; /* the least and the most u, then v, where each image is not only 0 that changes nothing, then where it is above 1 / LEVELS, 2 / LEVELS... */
    const float *peaks;  /* the highest value of each image in CELLS * CELLS parts of it, or NULL when more than that matters */
} Patterns;

static float smooth(float x) {
    x = x > 0 ? x < 1 ? x : 1 : 0;
    return x * x * (3 - 2 * x);
}

static float above(float x) { return x > 0 ? x : 0; }

static float shape(int64_t kind, float u, float v, float p) {
    const float pi = 3.14159265358979f;
    float r = u * u + v * v, bell = above(1 - r) * above(1 - r) * above(1 - r) * above(1 - r), q;
    switch (kind) {
    case 0: return 1;
    case 1: return r <= 1 ? 1.0f : 0.0f;
    case 2: return above(1 - r);
    case 3: return bell;
    case 4: return expf(-11.1033f * r);
    case 5: q = above(1 - sqrtf(r)); return q * q * q * q;
    case 6: return 1 - fmaxf(fabsf(u), fabsf(v));
    case 7: q = fmaxf(p, 1e-9f); return smooth((1 - fabsf(u)) / q) * smooth((1 - fabsf(v)) / q);
    case 8: return (u + 1) / 2 * (1 - p);
    case 9: return above(1 - r) * (1 + cosf(pi * (3 + 12 * p) * u)) / 2;
    case 10: return bell * (u < 0 ? 1 : smooth(1 - u / fmaxf(1 - p, 1e-9f)));
    case 11: return bell * (1 - fabsf(u)) * (1 - fabsf(u));
    case 12: return 6.75f * r * above(1 - r) * above(1 - r) * smooth((1 - 2 * p - u) / fmaxf(2 - 2 * p, 1e-9f));
    case 13: q = above(fabsf(u) - p * 0.77f); return above(1 - 20 * (q * q + v * v));
    case 14: return above(1 - sqrtf(r));
    default: return fminf((u + 1) / 2 + p, 1);
    }
}

static int64_t around(int64_t at, int64_t size) { return at < 0 ? at + size : at < size ? at : at - size; }

/* The first channels of an image that repeats, at (u, v) from -1 to 1 */
static void read_image(const Patterns *all, int64_t level, float u, float v, int64_t channels, float *found) {
    int64_t rows = all->rows[level], columns = all->columns[level], depth = all->depth;
    float x = (u + 1) / 2 * columns - 0.5f, y = (v + 1) / 2 * rows - 0.5f, left = (float)((int64_t)(x + 1) - 1), top = (float)((int64_t)(y + 1) - 1), fx = x - left, fy = y - top;
    int64_t x0 = around((int64_t)left, columns), x1 = around((int64_t)left + 1, columns), y0 = around((int64_t)top, rows), y1 = around((int64_t)top + 1, rows);
    const float *upper = all->pixels + all->starts[level] + y0 * columns * depth, *lower = all->pixels + all->starts[level] + y1 * columns * depth;
    for (int64_t i = 0; i < channels; i++)
        found[i] = (upper[x0 * depth + i] * (1 - fx) + upper[x1 * depth + i] * fx) * (1 - fy) + (lower[x0 * depth + i] * (1 - fx) + lower[x1 * depth + i] * fx) * fy;
}

/* The columns from *first to *last where least < (x * slope + rest) / half <= most can be true, x being the distance to the middle */
static void narrow(double slope, double rest, double half, double least, double most, double middle, double frame, int64_t width, int64_t *first, int64_t *last) {
    if (fabs(slope) < 1e-5) return;
    double a = (least * half - rest) / slope, b = (most * half - rest) / slope, low = (fmin(a, b) / frame + middle) * width - 2, high = (fmax(a, b) / frame + middle) * width + 2;
    if (low > (double)*first) *first = low < (double)*last ? (int64_t)low : *last;
    if (high < (double)*last) *last = high > (double)*first ? (int64_t)high : *first;
}

static void draw_row(const Patterns *all, int64_t at, int64_t row, float *image, double *sums, float lowest) {
    int64_t width = all->width, channels = all->channels, first = all->boxes[4 * at], last = all->boxes[4 * at + 2], level = all->chosen[at];
    double middle = all->middles[2 * at];
    float y = (float)(((row + 0.5) / all->height - all->middles[2 * at + 1]) * all->frame_y), c = all->turns[2 * at], s = all->turns[2 * at + 1];
    float wide = all->halves[2 * at], tall = all->halves[2 * at + 1], p = all->parameters[at], along = y * s, up = y * c;
    const float *value = all->values + at * channels;
    int64_t shown = all->mode == OVER && all->kind < 0 && all->depth == 4 ? 4 : 1;
    const float whole[4] = {-1, 1, -1, 1}, *bounds = all->kind < 0 ? all->bounds + 4 * LEVELS * level : whole, *peaks = all->peaks && all->mode == HIGHEST ? all->peaks + level * CELLS * CELLS : NULL;
    if (peaks && value[0] <= 0) return;
    if (peaks) bounds += 4 * (int64_t)fminf(lowest / value[0] * LEVELS, LEVELS - 1); /* what is not above the lowest pixel of the row changes nothing */
    if (bounds[0] >= bounds[1]) return;
    narrow(c, along, wide, bounds[0], bounds[1], middle, all->frame_x, width, &first, &last);
    narrow(-s, up, tall, bounds[2], bounds[3], middle, all->frame_x, width, &first, &last);
    int64_t column = first % width;
    if (column < 0) column += width;
    for (int64_t i = first; i < last; i++, column = column + 1 < width ? column + 1 : 0) {
        float x = (float)(((i + 0.5) / width - middle) * all->frame_x), u = (x * c + along) / wide, v = (up - x * s) / tall, found[4];
        if (!(u > bounds[0] && u <= bounds[1] && v > bounds[2] && v <= bounds[3])) continue; /* patterns side by side do not share a pixel */
        if (peaks && image[column] >= value[0] * peaks[(int64_t)fminf((v + 1) * (CELLS / 2), CELLS - 1) * CELLS + (int64_t)fminf((u + 1) * (CELLS / 2), CELLS - 1)]) continue;
        if (all->kind < 0) read_image(all, level, u, v, shown, found);
        else found[0] = shape(all->kind, u, v, p);
        if (all->mode == ADD) {
            for (int64_t j = 0; j < channels; j++) sums[column * channels + j] += found[0] * value[j];
        } else if (all->mode == HIGHEST) {
            for (int64_t j = 0; j < channels; j++) image[column * channels + j] = fmaxf(image[column * channels + j], found[0] * value[j]);
        } else {
            float *pixel = image + column * 4, alpha = found[shown - 1] * value[3];
            for (int64_t j = 0; j < 3; j++) pixel[j] = pixel[j] * (1 - alpha) + (shown == 4 ? found[j] * value[j] : value[j]) * alpha;
            pixel[3] = pixel[3] * (1 - alpha) + alpha;
        }
    }
}

API int64_t patterns_version(void) { return PATTERNS; }

/* Puts the patterns on the rows from `first` to `last` of an image, each after those before it. 0 without memory for it. */
API int64_t draw_patterns(const Patterns *all, float *image, int64_t first, int64_t last) {
    int64_t height = all->height, length = all->width * all->channels;
    double *sums = all->mode == ADD ? calloc((size_t)((last - first) * length), sizeof(double)) : NULL;
    float *lowest = calloc((size_t)(last - first), sizeof(float)); /* of each row, some patterns ago */
    if (all->mode == ADD && !sums || !lowest) {
        free(sums);
        free(lowest);
        return 0;
    }
    for (int64_t at = 0; at < all->count; at++) {
        int64_t top = all->boxes[4 * at + 1], bottom = all->boxes[4 * at + 3], base = top / height * height;
        if (all->peaks && all->mode == HIGHEST && at % OFTEN == OFTEN - 1)
            for (int64_t row = first; row < last; row++) {
                float least = image[row * length];
                for (int64_t i = 1; i < length; i++) least = image[row * length + i] < least ? image[row * length + i] : least;
                lowest[row - first] = least;
            }
        if (all->boxes[4 * at] >= all->boxes[4 * at + 2]) continue;
        for (base -= top < base ? height : 0; base < bottom; base += height) {
            int64_t row = base + first > top ? base + first : top, end = base + last < bottom ? base + last : bottom;
            for (; row < end; row++) draw_row(all, at, row, image + (row - base) * length, sums ? sums + (row - base - first) * length : NULL, lowest[row - base - first]);
        }
    }
    if (sums)
        for (int64_t i = 0; i < (last - first) * length; i++) image[first * length + i] += (float)sums[i];
    free(sums);
    free(lowest);
    return 1;
}
