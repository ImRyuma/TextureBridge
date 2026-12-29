/* The slow part of spp_brush.py, which does the same with numpy where this library is missing: how much each stamp of a brush covers each texel,
   and how smudges move the image. Every number that is an index here was made by spp_brush.py, or is kept in its bounds below: what comes from a
   project are places, sizes and images, which can be anything, even not a number.
   Built by build_strokes.py. VERSION changes with what the functions take. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum { VERSION = 9, SMALL = 64, LARGE = 4096, RADII = 385, TEXELS = 65, MOST = 1 << 24 }; /* MOST: parts of a stroke, and stamps found at once */
enum { CAMERA, TANGENT_PLANAR, UV, TANGENT_WRAP, VIEW };
#define FINEST 2.0f

typedef struct {
    int64_t texels;
    const float *points, *normals, *sizes; /* of each texel, as these */
    const int32_t *faces;
    const float *steps, *longest; /* of each triangle: how far the next pixel is, to the right and down, and the longest of both */
    const float *small, *large;   /* the lowest and the highest corner of each SMALL and of each LARGE texels */
} Mesh;

typedef struct {
    int64_t levels; /* the image and its smaller versions, one after the other */
    const int64_t *rows, *columns, *starts;
    const float *pixels;
    int64_t depths; /* whether there is something in the cells of 1, 2, 4... pixels or in the two around them */
    const int64_t *filled_rows, *filled_columns, *filled_starts;
    const uint8_t *filled;
} Picture;

typedef struct {
    int64_t alignment, culling, shape;
    double limit, hardness;
    int64_t stamps;
    const float *centres, *normals, *axes, *radii, *flows, *reach; /* of each stamp */
    const float *table;                                            /* of a round brush: its opacity by distance and size of a texel */
    const Picture *alpha;                                          /* or NULL */
    const int64_t *alpha_at, *colors_at;                           /* the first of its pictures in `alpha` and `colors`, of each stamp */
    int64_t shades;
    const Picture *colors; /* what the brush paints, one for each component, and its own opacity when there is one more */
    int64_t has_opacity;
    const float *stencil; /* what a stencil leaves of each stamp on each texel, or NULL */
} Brush;

typedef struct {
    float across, up, step[2][2]; /* the place on the brush, and how much it changes to the right and down */
} Place;

static float dot(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static float smoothstep(float t) {
    t = t > 0 ? t < 1 ? t : 1 : 0;
    return t * t * (3 - 2 * t);
}

static int64_t within(int64_t at, int64_t size) { return at < 0 ? 0 : at < size ? at : size - 1; }

static float shape_of(const Brush *brush, float r) {
    float hard = (float)brush->hardness, soft = 1 - hard > 1e-3f ? 1 - hard : 1e-3f, bell = 1 - r * r > 0 ? 1 - r * r : 0;
    switch (brush->shape) {
    case 0: return smoothstep((1 - r) / soft);
    case 1: r = smoothstep((1 - r) / 0.8f) / soft; break;
    case 2: r = bell * bell * bell * bell / soft; break;
    default: r = bell / soft;
    }
    return r < 1 ? r : 1;
}

static float round_alpha(const Brush *brush, float r, float width) {
    if (brush->hardness < 0.9 && width < 0.02f) return shape_of(brush, r);
    r = fminf(r * ((RADII - 1) / (1 + FINEST)), RADII - 1.001f), width = fminf(width * ((TEXELS - 1) / FINEST), TEXELS - 1.001f);
    int i = (int)r, j = (int)width;
    const float *at = brush->table + (int64_t)j * RADII + i;
    r -= i, width -= j;
    return (at[0] * (1 - r) + at[1] * r) * (1 - width) + (at[RADII] * (1 - r) + at[RADII + 1] * r) * width;
}

static float bilinear(const Picture *picture, int64_t level, float a, float b) {
    int64_t rows = picture->rows[level], columns = picture->columns[level];
    float x = a * columns + 0.5f, y = b * rows + 0.5f;
    int64_t right = (int64_t)x, down = (int64_t)y;
    x -= right, y -= down;
    const float *pixels = picture->pixels + picture->starts[level], *top = pixels + within(down - 1, rows) * columns, *under = pixels + within(down, rows) * columns;
    int64_t left = within(right - 1, columns);
    right = within(right, columns);
    float first = top[left] + (top[right] - top[left]) * x, second = under[left] + (under[right] - under[left]) * x;
    return first + (second - first) * y;
}

/* The samples Painter takes in a pixel, see SAMPLES in spp_effects.py */
static const float SAMPLES[8][3] = {{-1, -1, 1}, {0, -1, 2}, {-1, 0, 2}, {0, 0, 5}, {1, 0, 2}, {-1, 1, 1}, {0, 1, 2}, {1, 1, 1}};

static float picture_at(const Picture *picture, const Place *place) {
    float across = place->across, up = place->up, total = 0;
    float texels = sqrtf((float)picture->rows[0] * picture->columns[0]) / 2 * sqrtf(fabsf(place->step[0][0] * place->step[1][1] - place->step[0][1] * place->step[1][0]));
    if (!(texels > 1)) {
        if (!(fabsf(across) <= 1 && fabsf(up) <= 1)) return 0;
        return bilinear(picture, 0, (across + 1) / 2, (1 - up) / 2);
    }
    float spread = texels < 2 ? texels - 1 : 1, level = texels > 3 ? fminf(log2f(texels / 3), (float)(picture->levels - 1)) : 0;
    int64_t lowest = (int64_t)level;
    float fraction = level - lowest;
    for (int i = 0; i < 8; i++) {
        float x = SAMPLES[i][0] / 3 * spread, y = -SAMPLES[i][1] / 3 * spread;
        float a = across + x * place->step[0][0] + y * place->step[1][0], b = up + x * place->step[0][1] + y * place->step[1][1];
        if (!(fabsf(a) <= 1 && fabsf(b) <= 1)) continue;
        a = (a + 1) / 2, b = (1 - b) / 2;
        float value = bilinear(picture, lowest, a, b);
        if (fraction > 0) value += (bilinear(picture, within(lowest + 1, picture->levels), a, b) - value) * fraction;
        total += value * (SAMPLES[i][2] / 16);
    }
    return total;
}

/* Whether a picture may be over 0 around a place, for pixels that move it by `step` at most. */
static int may_paint(const Picture *picture, float across, float up, float step) {
    int64_t rows = picture->rows[0], columns = picture->columns[0], depth = 0;
    float reach = 1.5f * step * ((rows > columns ? rows : columns) / 2.0f) + 2;
    while (depth < picture->depths && !((float)((int64_t)2 << depth) >= reach)) depth++;
    if (depth == picture->depths) return 1;
    across = across > -1 ? across < 1 ? across : 1 : -1, up = up > -1 ? up < 1 ? up : 1 : -1;
    int64_t x = within((int64_t)((across + 1) * (columns / 2.0f)) >> depth, picture->filled_columns[depth]);
    int64_t y = within((int64_t)((1 - up) * (rows / 2.0f)) >> depth, picture->filled_rows[depth]);
    return picture->filled[picture->filled_starts[depth] + y * picture->filled_columns[depth] + x];
}

/* What a stamp leaves on a texel, from 0 to 1, and in `place` where the pictures of the brush are read. */
static float opacity_of(const Mesh *mesh, const Brush *brush, int64_t stamp, int64_t texel, Place *place) {
    const float *point = mesh->points + 3 * texel, *centre = brush->centres + 3 * stamp, *normal = brush->normals + 3 * stamp, *axes = brush->axes + 6 * stamp;
    float radius = brush->radii[stamp], reach = brush->reach[stamp] / radius, opacity;
    float d[3] = {(point[0] - centre[0]) / radius, (point[1] - centre[1]) / radius, (point[2] - centre[2]) / radius}, square = dot(d, d);
    if (!(square < reach * reach)) return 0;
    float facing = dot(mesh->normals + 3 * texel, normal);
    if (brush->culling && !(facing > brush->limit - 0.25)) return 0; /* the other side of the mesh */
    /* Exact where the axes of the texels follow the tilt, close elsewhere */
    float height = fabsf(dot(d, normal)), width = mesh->sizes[texel] / radius * (1 + fabsf(facing)) / 2, wider = 1;
    int is_wrapped = brush->alignment == TANGENT_WRAP, has_pictures = brush->alpha || brush->shades;
    const Picture *alpha = brush->alpha ? brush->alpha + brush->alpha_at[stamp] : NULL;
    if (has_pictures || brush->alignment == VIEW) place->across = dot(d, axes), place->up = dot(d, axes + 3);
    if (alpha && !(fabsf(place->across) < 1 + 2 * width && fabsf(place->up) < 1 + 2 * width && height - width < 1)) return 0;
    float across = square - height * height;
    across = across > 0 ? sqrtf(across) : 0;
    height -= is_wrapped || brush->alignment == TANGENT_PLANAR ? width : width / 2;
    height = height > 0 ? height : 0;
    if (!(height < 1)) return 0;
    if (is_wrapped) wider = 1 - 0.9f * height * height, wider = 1 / (wider > 1e-3f ? wider : 1e-3f);
    if (has_pictures || brush->alignment == VIEW) {
        place->across *= wider, place->up *= wider;
        across = sqrtf(place->across * place->across + place->up * place->up);
    } else
        across *= wider;
    if (has_pictures) {
        int32_t face = mesh->faces[texel];
        if (alpha && !may_paint(alpha, place->across, place->up, mesh->longest[face] / radius * wider)) return 0;
        const float *steps = mesh->steps + 6 * (int64_t)face;
        for (int i = 0; i < 4; i++) place->step[i / 2][i % 2] = dot(steps + 3 * (i / 2), axes + 3 * (i % 2)) / radius * wider;
    }
    opacity = alpha ? picture_at(alpha, place) : round_alpha(brush, across, width);
    opacity *= is_wrapped ? smoothstep((1 - height) * 5) : 1 - height;
    if (brush->culling) opacity *= smoothstep((float)(0.5 + 2 * (facing - brush->limit)));
    opacity *= brush->flows[stamp];
    if (brush->stencil) opacity *= brush->stencil[texel];
    return opacity > 1e-6f ? opacity : 0;
}

static int is_near(const Brush *brush, int64_t stamp, const float *box) {
    const float *centre = brush->centres + 3 * stamp;
    float reach = brush->reach[stamp], total = 0;
    for (int i = 0; i < 3; i++) {
        float away = centre[i] < box[i] ? box[i] - centre[i] : centre[i] > box[3 + i] ? centre[i] - box[3 + i] : 0;
        total += away * away;
    }
    return total <= reach * reach * 1.0001f;
}

/* The square of how far a place is from a box, a little less for what is lost by rounding. */
static double distance_to(const double *place, const float *box) {
    double total = 0;
    for (int i = 0; i < 3; i++) {
        double away = place[i] < box[i] ? box[i] - place[i] : place[i] > box[3 + i] ? place[i] - box[3 + i] : 0;
        total += away * away;
    }
    return total * (1 - 1e-9);
}

/* `through` gets what the stamps let through on the texels from `first` (a multiple of LARGE) to `last`: one over the other, or only the
   strongest. The stamps come in `order`. `values` gets the colors of the brush, times what covers the texel. 0 when no stamp is near; -1
   without memory. */
API int64_t paint_texels(const Mesh *mesh, const Brush *brush, const int64_t *order, int64_t first, int64_t last, int64_t is_strongest, double *through, double *values) {
    int64_t *near_ones = NULL, found = 0, shades = brush->shades;
    for (int64_t large = first / LARGE; large * LARGE < last; large++) {
        int64_t count = 0;
        for (int64_t i = 0; i < brush->stamps; i++) {
            if (!is_near(brush, order[i], mesh->large + 6 * large)) continue;
            if (!near_ones && !(near_ones = malloc(brush->stamps * sizeof *near_ones))) return -1;
            near_ones[count++] = order[i];
        }
        if (!count) continue;
        if (!found) {
            found = 1;
            for (int64_t i = 0; i < last - first; i++) through[i] = 1;
            for (int64_t i = 0; i < (last - first) * shades; i++) values[i] = 0;
        }
        int64_t end = (large + 1) * LARGE < last ? (large + 1) * LARGE : last;
        for (int64_t start = large * LARGE; start < end; start += SMALL) {
            int64_t stop = start + SMALL < end ? start + SMALL : end;
            for (int64_t i = 0; i < count; i++) {
                if (!is_near(brush, near_ones[i], mesh->small + 6 * (start / SMALL))) continue;
                int is_open = 0;
                const Picture *colors = shades ? brush->colors + brush->colors_at[near_ones[i]] : NULL;
                for (int64_t texel = start; texel < stop; texel++) {
                    double *left = through + texel - first, *value = values + (texel - first) * shades;
                    if (!shades && *left <= 1e-6) continue; /* one more changes nothing */
                    is_open = 1;
                    Place place;
                    float opacity = opacity_of(mesh, brush, near_ones[i], texel, &place);
                    if (!(opacity > 0)) continue;
                    if (brush->has_opacity) opacity *= picture_at(colors + shades, &place);
                    double kept = opacity < 1 ? 1 - (double)opacity : 0;
                    for (int64_t k = 0; k < shades; k++) value[k] = value[k] * kept + (1 - kept) * picture_at(colors + k, &place);
                    if (is_strongest) *left = kept < *left ? kept : *left;
                    else *left *= kept;
                }
                if (!is_open) break;
            }
        }
    }
    free(near_ones);
    return found;
}

/* Puts together what `paint_texels` gives for the texels of each pixel, numbered from `low`. */
API void join_texels(int64_t count, const int32_t *pixel, int64_t low, int64_t is_strongest, int64_t shades, const double *through, const double *values, double *left, double *total) {
    for (int64_t i = 0; i < count; i++) {
        double *mine = left + (pixel[i] - low), *color = total + (pixel[i] - low) * shades;
        for (int64_t k = 0; k < shades; k++) color[k] = color[k] * through[i] + values[i * shades + k];
        *mine = !is_strongest ? *mine * through[i] : through[i] < *mine ? through[i] : *mine;
    }
}

/* As `paint_texels`, for a brush that is flat on the texture: some of its rows. */
API void paint_rows(const Brush *brush, const double *centres, const int32_t *rank, int64_t height, int64_t width, int64_t top, int64_t bottom, int64_t is_strongest, double *through) {
    float texel = (float)(1 / sqrt((double)height * width));
    for (int64_t i = 0; i < (bottom - top) * width; i++) through[i] = 1;
    for (int64_t stamp = 0; stamp < brush->stamps; stamp++) {
        const float *axes = brush->axes + 6 * stamp;
        double middle_x = centres[3 * stamp] * width - 0.5, middle_y = (1 - centres[3 * stamp + 1]) * height - 0.5;
        double reach = brush->reach[stamp], left = ceil(middle_x - reach * width), right = floor(middle_x + reach * width);
        double high = ceil(middle_y - reach * height), low = floor(middle_y + reach * height);
        float radius = brush->radii[stamp], wide = texel / radius;
        left = left > 0 ? left : 0, right = right < width - 1 ? right : width - 1;
        high = high > top ? high : top, low = low < bottom - 1 ? low : bottom - 1;
        if (!(left <= right && high <= low)) continue;
        for (int64_t y = (int64_t)high; y <= (int64_t)low; y++)
            for (int64_t x = (int64_t)left; x <= (int64_t)right; x++) {
                double *mine = through + (y - top) * width + x;
                if (rank[y * width + x] < 0) continue;
                float dx = (float)((x - middle_x) / width) / radius, dy = (float)((middle_y - y) / height) / radius, opacity;
                if (brush->alpha) {
                    Place place = {dx * axes[0] + dy * axes[1], dx * axes[3] + dy * axes[4],
                                   {{axes[0] / width / radius, axes[3] / width / radius}, {-axes[1] / height / radius, -axes[4] / height / radius}}};
                    opacity = picture_at(brush->alpha + brush->alpha_at[stamp], &place);
                } else
                    opacity = round_alpha(brush, sqrtf(dx * dx + dy * dy), wide);
                opacity *= brush->flows[stamp];
                double kept = opacity < 1 ? 1 - (double)opacity : 0;
                *mine = !is_strongest ? *mine * kept : kept < *mine ? kept : *mine;
            }
    }
}

typedef struct {
    int64_t count, room, *ends; /* of the texels of each stamp */
    int32_t *texels, *pixels;   /* the texels that change, and the four pixels that each gets a value from */
    float *opacities, *weights;
} Moves;

API void free_moves(Moves *moves) {
    if (!moves) return;
    free(moves->ends), free(moves->texels), free(moves->pixels), free(moves->opacities), free(moves->weights), free(moves);
}

/* array: the address of a pointer of any type, which only memcpy may read as another one. */
static int grown(void *array, int64_t room, size_t size) {
    void *more;
    memcpy(&more, array, sizeof more);
    more = realloc(more, (size_t)room * size);
    if (more) memcpy(array, &more, sizeof more);
    return more != NULL;
}

/* The stamps near each of the LARGE texels from `starts`, in their `order`, and how many each has: for the graphics card. Gives how many there
   are in all, and writes no more than `room`. */
API int64_t near_stamps(const Mesh *mesh, const Brush *brush, const int64_t *order, int64_t count, const int64_t *starts, int64_t *counts, int64_t room, int32_t *near_ones) {
    int64_t total = 0;
    for (int64_t j = 0; j < count; j++) {
        int64_t before = total;
        for (int64_t i = 0; i < brush->stamps; i++) {
            if (!is_near(brush, order[i], mesh->large + 6 * (starts[j] / LARGE))) continue;
            if (total < room) near_ones[total] = (int32_t)order[i];
            total++;
        }
        counts[j] = total - before;
    }
    return total;
}

/* The blocks of SMALL texels near the stamps from `first` to `last`, with their stamp: for the graphics card. As near_stamps. */
API int64_t near_blocks(const Mesh *mesh, const Brush *brush, int64_t first, int64_t last, int64_t room, int32_t *pairs) {
    int64_t total = 0, blocks = (mesh->texels + SMALL - 1) / SMALL, wide = LARGE / SMALL;
    for (int64_t stamp = first; stamp < last; stamp++)
        for (int64_t large = 0; large * LARGE < mesh->texels; large++) {
            if (!is_near(brush, stamp, mesh->large + 6 * large)) continue;
            for (int64_t block = large * wide; block < (large + 1) * wide && block < blocks; block++) {
                if (!is_near(brush, stamp, mesh->small + 6 * block)) continue;
                if (total < room) pairs[2 * total] = (int32_t)stamp, pairs[2 * total + 1] = (int32_t)block;
                total++;
            }
        }
    return total;
}

/* Adds the texels that a stamp covers, in order, with its opacity; 0 without memory. */
static int cover_texels(const Mesh *mesh, const Brush *brush, int64_t stamp, Moves *moves) {
    Place place;
    for (int64_t large = 0; large * LARGE < mesh->texels; large++) {
        if (!is_near(brush, stamp, mesh->large + 6 * large)) continue;
        int64_t end = (large + 1) * LARGE < mesh->texels ? (large + 1) * LARGE : mesh->texels;
        if (moves->count + LARGE > moves->room) {
            moves->room = 2 * moves->room + LARGE;
            if (!grown(&moves->texels, moves->room, sizeof *moves->texels) || !grown(&moves->opacities, moves->room, sizeof *moves->opacities)) return 0;
        }
        for (int64_t start = large * LARGE; start < end; start += SMALL) {
            if (!is_near(brush, stamp, mesh->small + 6 * (start / SMALL))) continue;
            int64_t stop = start + SMALL < end ? start + SMALL : end;
            for (int64_t texel = start; texel < stop; texel++) {
                float opacity = opacity_of(mesh, brush, stamp, texel, &place);
                if (opacity > 0) moves->texels[moves->count] = (int32_t)texel, moves->opacities[moves->count++] = opacity;
            }
        }
    }
    return 1;
}

/* The texel closest to each stamp and less than its radius from it, or the first of all; the first one of those as close. */
API void closest_texels(const Mesh *mesh, int64_t stamps, const double *centres, const double *radii, int64_t *texels) {
    for (int64_t stamp = 0; stamp < stamps; stamp++) {
        const double *centre = centres + 3 * stamp;
        double best = radii[stamp] * radii[stamp];
        texels[stamp] = 0;
        /* First those of the closest box, so that few others are left */
        int64_t larges = (mesh->texels + LARGE - 1) / LARGE, start = 0;
        double least = HUGE_VAL;
        for (int64_t large = 0; large < larges; large++) {
            double away = distance_to(centre, mesh->large + 6 * large);
            if (away < least) least = away, start = large;
        }
        for (int64_t i = 0; i < larges; i++) {
            int64_t large = i ? i - (i <= start) : start, end = (large + 1) * LARGE < mesh->texels ? (large + 1) * LARGE : mesh->texels;
            if (distance_to(centre, mesh->large + 6 * large) > best) continue;
            for (int64_t small = large * LARGE; small < end; small += SMALL) {
                if (distance_to(centre, mesh->small + 6 * (small / SMALL)) > best) continue;
                for (int64_t texel = small; texel < small + SMALL && texel < end; texel++) {
                    const float *point = mesh->points + 3 * texel;
                    double d[3] = {point[0] - centre[0], point[1] - centre[1], point[2] - centre[2]}, square = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (square < best || (square == best && texel < texels[stamp])) best = square, texels[stamp] = texel;
                }
            }
        }
    }
}

typedef struct {
    int64_t height, width;
    double left, low, columns, rows;                /* the UV tiles of the texture */
    const float *normals, *heights, *slopes, *starts; /* the plane of each triangle, and where it is in UV */
    const int32_t *texel_pixel, *rank;
} Texture;

typedef struct {
    double centre[3], normal[3], axes[6], radius;
    double cells; /* on a side */
} Stamp;

static void place_on(const Mesh *mesh, const Stamp *stamp, int64_t texel, float *place) {
    const float *point = mesh->points + 3 * texel;
    for (int k = 0; k < 2; k++) {
        place[k] = 0;
        for (int i = 0; i < 3; i++) place[k] += (point[i] - (float)stamp->centre[i]) * (float)(stamp->axes[3 * k + i] / stamp->radius);
    }
}

/* The number of a place of a stamp in squares of a quarter of its cells, `side` on a side: they go from -3 to 3. */
static int64_t spot(const float *place, double cells, int64_t side) {
    float x = floorf((place[0] + 1) / 8 * (float)cells), y = floorf((place[1] + 1) / 8 * (float)cells), least = (float)-(side / 3), most = (float)(side - side / 3 - 1);
    if (!(x >= least && x <= most && y >= least && y <= most)) return -1;
    return ((int64_t)y + side / 3) * side + (int64_t)x + side / 3;
}

/* How a stamp changes the image: the four pixels that each of its texels gets a value from, and their weights. `before`: the stamp before, which
   covers the texels `lasts`. 0 without memory. */
static int drag_texels(const Mesh *mesh, const Texture *texture, const Stamp *before, const Stamp *stamp, int64_t last_count, const int32_t *lasts,
                       int64_t count, const int32_t *texels, const float *opacities, int32_t *pixels, float *weights) {
    double half = before->cells / 2.0, cell = 2 * before->radius / before->cells;
    double size[2] = {texture->width / texture->columns, texture->height / texture->rows}, low[2] = {texture->left, texture->low};
    float middle[2], across[2], up[2], blur[2];
    int32_t face = -1, *known = NULL;
    int64_t side = 3 * ((int64_t)(before->cells > stamp->cells ? before->cells : stamp->cells) / 4 + 2);
    for (int64_t i = 0; i < count; i++) {
        float place[2], shift[2], position[2], *weight = weights + 4 * i, total = 0;
        int32_t *pixel = pixels + 4 * i;
        if (mesh->faces[texels[i]] != face) { /* as seen along the normal of the stamp before */
            face = mesh->faces[texels[i]];
            const float *plane = texture->normals + 3 * (int64_t)face, *slopes = texture->slopes + 6 * (int64_t)face;
            double facing = plane[0] * before->normal[0] + plane[1] * before->normal[1] + plane[2] * before->normal[2];
            for (int k = 0; k < 2; k++) {
                const float *slope = slopes + 3 * k;
                double along = slope[0] * before->normal[0] + slope[1] * before->normal[1] + slope[2] * before->normal[2], sums[3] = {0, 0, 0};
                along = fabs(facing) < 0.05 ? 0 : along / facing;
                for (int j = 0; j < 3; j++) {
                    double part = slope[j] - plane[j] * along;
                    sums[0] += part * before->centre[j], sums[1] += part * before->axes[j], sums[2] += part * before->axes[3 + j];
                }
                double at = (sums[0] + along * texture->heights[face] + texture->starts[2 * (int64_t)face + k] - low[k]) * size[k];
                double right = sums[1] * size[k], down = sums[2] * size[k], sharp = 1.5 - 2 * cell * sqrt(right * right + down * down);
                blur[k] = (float)(sharp > 1e-3 ? sharp < 1 ? sharp : 1 : 1e-3);
                middle[k] = (float)(k ? texture->height - at : at), across[k] = (float)(k ? -right : right), up[k] = (float)(k ? -down : down);
            }
        }
        place_on(mesh, stamp, texels[i], place);
        for (int k = 0; k < 2; k++) shift[k] = (floorf((place[k] + 1) * (float)half) + (float)(0.5 - half)) * (float)cell;
        float part[2];
        int64_t corner[2];
        for (int k = 0; k < 2; k++) {
            position[k] = middle[k] + across[k] * shift[0] + up[k] * shift[1];
            float first = floorf(position[k] + 0.5f), most = (float)((k ? texture->height : texture->width) - 1);
            part[k] = smoothstep((position[k] - first) / blur[k] + 0.5f);
            corner[k] = (int64_t)(first > 1 ? first < most ? first : most : 1) - 1;
        }
        for (int j = 0; j < 4; j++) {
            pixel[j] = texture->rank[(corner[1] + j / 2) * texture->width + corner[0] + j % 2];
            weight[j] = pixel[j] < 0 ? 0 : (j % 2 ? part[0] : 1 - part[0]) * (j / 2 ? part[1] : 1 - part[1]);
            total += weight[j];
        }
        if (!(total >= 0.5f)) {
            /* Beyond the edge of a UV island, what the stamp before covered at the same place */
            if (!known) {
                if (!(known = calloc((size_t)(side * side), sizeof *known))) return 0;
                for (int64_t j = 0; j < last_count; j++) {
                    float at[2];
                    place_on(mesh, before, lasts[j], at);
                    int64_t here = spot(at, before->cells, side);
                    if (here >= 0 && !known[here]) known[here] = texture->texel_pixel[lasts[j]] + 1;
                }
            }
            int64_t here = spot(place, stamp->cells, side);
            for (int j = 0; j < 4; j++) pixel[j] = here >= 0 && known[here] ? known[here] - 1 : texture->texel_pixel[texels[i]], weight[j] = 0.25f;
            total = 1;
        }
        for (int j = 0; j < 4; j++) pixel[j] = pixel[j] < 0 ? 0 : pixel[j], weight[j] = weight[j] / total * opacities[i];
    }
    free(known);
    return 1;
}

/* What the stamps of a smudge from `first`, over 0, to `last` do to what the stamp before each covered, for `apply_moves`. NULL without memory.
   pairs: NULL, or the `count` ones of near_blocks from the stamp before `first`, with what the graphics card found on the texels of each. */
API Moves *prepare_moves(const Mesh *mesh, const Texture *texture, const Brush *brush, const Stamp *stamps, int64_t first, int64_t last, int64_t count, const int32_t *pairs,
                         const float *covered) {
    Moves *moves = calloc(1, sizeof *moves);
    int is_done = moves && (moves->ends = calloc((size_t)(last - first + 2), sizeof *moves->ends)) != NULL;
    if (pairs) {
        int64_t at = 0, most = 0;
        for (int64_t i = 0; i < count * SMALL; i++) most += covered[i] > 0;
        is_done = is_done && grown(&moves->texels, most + 1, sizeof *moves->texels) && grown(&moves->opacities, most + 1, sizeof *moves->opacities);
        for (int64_t i = first - 1; is_done && i < last; i++) {
            for (; at < count && pairs[2 * at] == i; at++)
                for (int64_t j = 0; j < SMALL; j++)
                    if (covered[at * SMALL + j] > 0) moves->texels[moves->count] = pairs[2 * at + 1] * SMALL + (int32_t)j, moves->opacities[moves->count++] = covered[at * SMALL + j];
            moves->ends[i - first + 2] = moves->count;
        }
    }
    for (int64_t i = first - 1; !pairs && is_done && i < last; i++) is_done = cover_texels(mesh, brush, i, moves), moves->ends[i - first + 2] = moves->count;
    is_done = is_done && grown(&moves->pixels, 4 * moves->count + 1, sizeof *moves->pixels) && grown(&moves->weights, 4 * moves->count + 1, sizeof *moves->weights);
    for (int64_t i = first; is_done && i < last; i++) {
        const int64_t *at = moves->ends + i - first;
        is_done = drag_texels(mesh, texture, stamps + i - 1, stamps + i, at[1] - at[0], moves->texels + at[0], at[2] - at[1], moves->texels + at[1], moves->opacities + at[1], moves->pixels + 4 * at[1], moves->weights + 4 * at[1]);
    }
    if (is_done) return moves;
    free_moves(moves);
    return NULL;
}

static void drag_image(int64_t count, const int32_t *texel_pixel, const int32_t *texels, const float *opacities, const int32_t *pixels, const float *weights, int64_t width,
                       double *image, double *work, uint8_t *is_touched) {
    for (int64_t i = 0; i < count; i++) {
        const double *own = image + texel_pixel[texels[i]] * width, *from[4];
        const float *weight = weights + 4 * i;
        double left = 1 - opacities[i];
        for (int j = 0; j < 4; j++) from[j] = image + pixels[4 * i + j] * width;
        for (int64_t k = 0; k < width; k++) work[i * width + k] = own[k] * left + from[0][k] * weight[0] + from[1][k] * weight[1] + from[2][k] * weight[2] + from[3][k] * weight[3];
    }
    for (int64_t i = 0; i < count; i++) {
        int64_t own = texel_pixel[texels[i]];
        for (int64_t k = 0; k < width; k++) image[own * width + k] = work[i * width + k];
        is_touched[own] = 1;
    }
}

/* Does `count` stamps to the image, of `width` values per pixel, and forgets them; 0 without memory. */
API int64_t apply_moves(Moves *moves, int64_t count, const int32_t *texel_pixel, int64_t width, double *image, uint8_t *is_touched) {
    int64_t most = 0;
    for (int64_t i = 0; i < count; i++) most = moves->ends[i + 2] - moves->ends[i + 1] > most ? moves->ends[i + 2] - moves->ends[i + 1] : most;
    double *work = malloc((size_t)(most * width + 1) * sizeof *work);
    int is_done = work != NULL;
    for (int64_t i = 0; work && i < count; i++) {
        int64_t at = moves->ends[i + 1], size = moves->ends[i + 2] - at;
        if (width == 2) drag_image(size, texel_pixel, moves->texels + at, moves->opacities + at, moves->pixels + 4 * at, moves->weights + 4 * at, 2, image, work, is_touched); /* a mask, faster when known here */
        else drag_image(size, texel_pixel, moves->texels + at, moves->opacities + at, moves->pixels + 4 * at, moves->weights + 4 * at, width, image, work, is_touched);
    }
    free(work), free_moves(moves);
    return is_done;
}

typedef struct {
    int64_t depths; /* boxes around FAN triangles, around FAN of those boxes... up to a single one; depth 0 has the smallest */
    const int64_t *starts, *counts;
    const double *boxes; /* the lowest and the highest corner */
    int64_t triangles;
    const int64_t *order;   /* the triangles, those close to each other together */
    const double *corners;  /* the three corners of each triangle in that order */
} Tree;

typedef struct {
    int64_t depth, index;
    double near; /* how deep the ray meets it */
} Node;

enum { FAN = 4, STACK = 256 };

/* The part of the line origin + t * way that is in a box; 0 when there is none. inverse: 1 / way. */
static int crosses(const double *box, const double *origin, const double *way, const double *inverse, double *start, double *end) {
    double low = -HUGE_VAL, high = HUGE_VAL;
    for (int i = 0; i < 3; i++) {
        if (way[i] == 0) {
            if (!(origin[i] >= box[i] && origin[i] <= box[3 + i])) return 0;
            continue;
        }
        double a = (box[i] - origin[i]) * inverse[i], b = (box[3 + i] - origin[i]) * inverse[i];
        if (a > b) { double swap = a; a = b, b = swap; }
        low = a > low ? a : low, high = b < high ? b : high;
    }
    *start = low, *end = high;
    return low <= high;
}

/* What the corners of a triangle weigh at a point of the plane, 0 when it is outside. */
static int weights_at(const double t[3][2], const double *point, double *u, double *v) {
    double e[2] = {t[1][0] - t[0][0], t[1][1] - t[0][1]}, g[2] = {t[2][0] - t[0][0], t[2][1] - t[0][1]}, d[2] = {point[0] - t[0][0], point[1] - t[0][1]};
    double area = e[0] * g[1] - e[1] * g[0];
    *u = (d[0] * g[1] - d[1] * g[0]) / area, *v = (d[1] * e[0] - d[0] * e[1]) / area;
    return *u >= -1e-9 && *v >= -1e-9 && *u + *v <= 1 + 1e-9;
}

/* Where the corners of a triangle are in a view (0..1, up), and 1 / their depth in `share`; 0 when one is behind the eye. */
static int seen_from(const double *corner, const double *matrix, double t[3][2], double *share) {
    int is_shown = 1;
    for (int k = 0; k < 3; k++, corner += 3) {
        t[k][0] = corner[0], t[k][1] = corner[1];
        if (!matrix) continue;
        double w = corner[0] * matrix[3] + corner[1] * matrix[7] + corner[2] * matrix[11] + matrix[15];
        is_shown &= w > 1e-9;
        for (int j = 0; j < 2; j++) t[k][j] = (corner[0] * matrix[j] + corner[1] * matrix[4 + j] + corner[2] * matrix[8 + j] + matrix[12 + j]) / w * 0.5 + 0.5;
        if (share) share[k] = 1 / w;
    }
    return is_shown;
}

typedef struct {
    const Tree *tree;
    const double *matrix, *point;
    int64_t *hit; /* and the weights of its corners, what is found so far */
    double *weights, best; /* 1 / how deep it is */
    int64_t at;
} Ray;

static void try_triangle(Ray *ray, int64_t at) {
    double t[3][2], share[3] = {1, 1, 1}, u, v;
    if (!seen_from(ray->tree->corners + 9 * at, ray->matrix, t, share) || !weights_at(t, ray->point, &u, &v)) return;
    share[0] *= 1 - u - v, share[1] *= u, share[2] *= v;
    double depth = share[0] + share[1] + share[2];
    if (*ray->hit >= 0 && (depth < ray->best || (depth == ray->best && ray->tree->order[at] < *ray->hit))) return;
    ray->best = depth, ray->at = at, *ray->hit = ray->tree->order[at];
    for (int k = 0; k < 3; k++) ray->weights[k] = share[k] / depth;
}

/* The triangle that a point of a view (0..1, up) shows, or -1, and the weights of its corners: the last one of those at the same distance.
   matrix: of the view (4 x 4, rows of positions), or NULL for the UV view, with a tree of the triangles in UV. guess: where one of a point close by
   is in the tree, or -1. */
static int64_t cast_point(const Tree *tree, const double *matrix, const double *point, int64_t *guess, double *weights) {
    double origin[3] = {point[0], point[1], 0}, way[3] = {0, 0, 1}, w0 = 1, w1 = 0;
    int64_t hit = -1;
    weights[0] = weights[1] = weights[2] = 0;
    if (matrix) { /* where the planes of its row and of its column meet */
        double a[4], b[4], square;
        for (int k = 0; k < 4; k++) a[k] = matrix[4 * k] - (2 * point[0] - 1) * matrix[4 * k + 3], b[k] = matrix[4 * k + 1] - (2 * point[1] - 1) * matrix[4 * k + 3];
        way[0] = a[1] * b[2] - a[2] * b[1], way[1] = a[2] * b[0] - a[0] * b[2], way[2] = a[0] * b[1] - a[1] * b[0];
        square = way[0] * way[0] + way[1] * way[1] + way[2] * way[2];
        if (!(square > 0)) return -1;
        origin[0] = (-a[3] * (b[1] * way[2] - b[2] * way[1]) - b[3] * (way[1] * a[2] - way[2] * a[1])) / square;
        origin[1] = (-a[3] * (b[2] * way[0] - b[0] * way[2]) - b[3] * (way[2] * a[0] - way[0] * a[2])) / square;
        origin[2] = (-a[3] * (b[0] * way[1] - b[1] * way[0]) - b[3] * (way[0] * a[1] - way[1] * a[0])) / square;
        w0 = origin[0] * matrix[3] + origin[1] * matrix[7] + origin[2] * matrix[11] + matrix[15];
        w1 = way[0] * matrix[3] + way[1] * matrix[7] + way[2] * matrix[11];
    }
    double inverse[3] = {1 / way[0], 1 / way[1], 1 / way[2]};
    Ray ray = {tree, matrix, point, &hit, weights, 0, 0};
    /* First the triangle of the point before, which is often the one: what is behind it is skipped */
    if (*guess >= 0) try_triangle(&ray, *guess);
    Node stack[STACK] = {{tree->depths - 1, 0, 0}};
    for (int used = 1; used;) {
        Node node = stack[--used];
        if (matrix && node.near > 0 && ray.best > 0 && node.near * ray.best > 1 + 1e-9) continue;
        int64_t first = node.index * FAN, last = node.depth ? tree->counts[node.depth - 1] : tree->triangles;
        last = first + FAN < last ? first + FAN : last;
        if (!node.depth) {
            for (int64_t at = first; at < last; at++) try_triangle(&ray, at);
            continue;
        }
        int bottom = used;
        for (int64_t child = first; child < last && used < STACK; child++) {
            double start, end;
            if (!crosses(tree->boxes + 6 * (tree->starts[node.depth - 1] + child), origin, way, inverse, &start, &end)) continue;
            double near = w0 + w1 * start, far = w0 + w1 * end;
            if (near > far) { double swap = near; near = far, far = swap; }
            if (matrix && far <= 0) continue; /* behind the eye */
            int at = used++;
            for (; matrix && at > bottom && stack[at - 1].near < near; at--) stack[at] = stack[at - 1]; /* the closest one is next */
            stack[at] = (Node){node.depth - 1, child, near};
        }
    }
    if (hit >= 0) *guess = ray.at;
    return hit;
}

/* The same for many points. which: of the `matrices`, for each point. */
API void cast_points(const Tree *tree, const double *matrices, const int64_t *which, int64_t count, const double *points, int64_t *hits, double *weights) {
    int64_t guess = -1;
    for (int64_t i = 0; i < count; i++) hits[i] = cast_point(tree, matrices ? matrices + 16 * which[i] : NULL, points + 2 * i, &guess, weights + 3 * i);
}

/* Which triangles a rectangle of a view touches, hidden or not: 1 in `touched`, by their place in the tree. */
API void find_touched(const Tree *tree, const double *matrix, const double *low, const double *high, uint8_t *touched) {
    double middle[2] = {(low[0] + high[0]) / 2, (low[1] + high[1]) / 2}, half[2] = {(high[0] - low[0]) / 2, (high[1] - low[1]) / 2};
    for (int64_t at = 0; at < tree->triangles; at++) {
        double t[3][2];
        int touches = seen_from(tree->corners + 9 * at, matrix, t, NULL);
        for (int j = 0; j < 2; j++) touches = touches && (t[0][j] >= low[j] || t[1][j] >= low[j] || t[2][j] >= low[j]) && (t[0][j] <= high[j] || t[1][j] <= high[j] || t[2][j] <= high[j]);
        for (int i = 0; touches && i < 3; i++) { /* separating axes: the sides of the triangle */
            double across[2] = {t[i][1] - t[(i + 1) % 3][1], t[(i + 1) % 3][0] - t[i][0]}, along[3];
            double centre = across[0] * middle[0] + across[1] * middle[1], reach = fabs(across[0]) * half[0] + fabs(across[1]) * half[1];
            for (int k = 0; k < 3; k++) along[k] = t[k][0] * across[0] + t[k][1] * across[1];
            touches = (along[0] >= centre - reach || along[1] >= centre - reach || along[2] >= centre - reach) && (along[0] <= centre + reach || along[1] <= centre + reach || along[2] <= centre + reach);
        }
        touched[at] = (uint8_t)touches;
    }
}

/* The first triangle met on the way down from `aboves` over each point along its normal, or -1: the first one of those at the same height. */
API void cast_down(const Tree *tree, int64_t count, const double *points, const double *normals, const double *aboves, int64_t *hits) {
    for (int64_t i = 0; i < count; i++) {
        const double *point = points + 3 * i, *normal = normals + 3 * i;
        int axis = fabs(normal[1]) < fabs(normal[0]) ? 1 : 0;
        axis = fabs(normal[2]) < fabs(normal[axis]) ? 2 : axis;
        double unit[3] = {axis == 0, axis == 1, axis == 2}, best = -HUGE_VAL, above = aboves[i];
        double side[3] = {normal[1] * unit[2] - normal[2] * unit[1], normal[2] * unit[0] - normal[0] * unit[2], normal[0] * unit[1] - normal[1] * unit[0]};
        double up[3] = {normal[1] * side[2] - normal[2] * side[1], normal[2] * side[0] - normal[0] * side[2], normal[0] * side[1] - normal[1] * side[0]};
        double square = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        hits[i] = -1;
        if (!(square > 0)) continue;
        double inverse[3] = {1 / normal[0], 1 / normal[1], 1 / normal[2]};
        Node stack[STACK] = {{tree->depths - 1, 0, 0}};
        for (int used = 1; used;) {
            Node node = stack[--used];
            double start, end;
            if (!crosses(tree->boxes + 6 * (tree->starts[node.depth] + node.index), point, normal, inverse, &start, &end)) continue;
            if (start * square > above + 1e-9 || end * square < best - 1e-9) continue;
            int64_t first = node.index * FAN, last = node.depth ? tree->counts[node.depth - 1] : tree->triangles;
            last = first + FAN < last ? first + FAN : last;
            if (node.depth) {
                for (int64_t child = first; child < last && used < STACK; child++) stack[used++] = (Node){node.depth - 1, child, 0};
                continue;
            }
            for (int64_t at = first; at < last; at++) {
                double x[3], y[3], z[3];
                for (int k = 0; k < 3; k++) {
                    const double *corner = tree->corners + 9 * at + 3 * k;
                    double d[3] = {corner[0] - point[0], corner[1] - point[1], corner[2] - point[2]};
                    x[k] = d[0] * side[0] + d[1] * side[1] + d[2] * side[2], y[k] = d[0] * up[0] + d[1] * up[1] + d[2] * up[2], z[k] = d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2];
                }
                double a = x[1] * y[2] - y[1] * x[2], b = x[2] * y[0] - y[2] * x[0], c = x[0] * y[1] - y[0] * x[1];
                if (!((a >= 0 && b >= 0 && c >= 0) || (a <= 0 && b <= 0 && c <= 0)) || (a == 0 && b == 0 && c == 0)) continue;
                double height = (a * z[0] + b * z[1] + c * z[2]) / (a + b + c);
                if (!(height <= above) || height < best || (height == best && tree->order[at] > hits[i])) continue;
                best = height, hits[i] = tree->order[at];
            }
        }
    }
}

typedef struct {
    const Tree *tree, *uv_tree;
    const int64_t *faces;
    const double *positions, *normals, *uv; /* of the corners */
    const double *ratios;                   /* Surface.uv_ratios */
    const float *along_u;
} Ground;

typedef struct {
    double spacing, smallest, size, turn, is_led; /* of the brush, see Surface.follow */
    double is_shaken, is_normal, is_around, amounts[4], states[15]; /* see Shake: jitter of the flow, size, turn and place; states[3 * use + part] */
} Pen;

typedef struct {
    double position[3], normal[3], pressure, unit, axes[6], flow, number; /* number: which one of those of its stroke that hit the mesh */
} Print;

typedef struct {
    int64_t count, room;
    Print *prints;
    int64_t *owners;
} Prints;

typedef struct {
    int64_t count;
    double *points, *steps_to, *travelled, *sizes, *steps; /* place and pressure, how they change until the next one, length so far, of this part */
} Path;

static double dots(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static double between(double low, double value, double high) { return value > low ? value < high ? value : high : low; }

static void between_corners(const Ground *ground, int64_t face, const double *weights, double *position, double *normal) {
    const int64_t *corner = ground->faces + 3 * face;
    for (int k = 0; k < 3; k++) {
        position[k] = normal[k] = 0;
        for (int i = 0; i < 3; i++) position[k] += ground->positions[3 * corner[i] + k] * weights[i], normal[k] += ground->normals[3 * corner[i] + k] * weights[i];
    }
    double length = sqrt(dots(normal, normal));
    for (int k = 0; k < 3; k++) normal[k] /= length > 1e-12 ? length : 1e-12;
}

static void weights_of(const Ground *ground, int64_t face, const double *position, double *weights) {
    const int64_t *corner = ground->faces + 3 * face;
    double b[3], c[3], d[3];
    for (int k = 0; k < 3; k++) {
        double a = ground->positions[3 * corner[0] + k];
        b[k] = ground->positions[3 * corner[1] + k] - a, c[k] = ground->positions[3 * corner[2] + k] - a, d[k] = position[k] - a;
    }
    double bb = dots(b, b), bc = dots(b, c), cc = dots(c, c), db = dots(d, b), dc = dots(d, c), area = bb * cc - bc * bc;
    area = area > 1e-30 ? area : 1e-30;
    weights[1] = (cc * db - bc * dc) / area, weights[2] = (bb * dc - bc * db) / area, weights[0] = 1 - weights[1] - weights[2];
}

static double uv_scale(const Ground *ground, int64_t face, const double *position) {
    const double *ratio = ground->ratios + 3 * face;
    double weights[3], least = ratio[0] < ratio[1] ? ratio[0] : ratio[1], mean;
    weights_of(ground, face, position, weights);
    least = ratio[2] < least ? ratio[2] : least, mean = dots(weights, ratio);
    return 1 / (mean > least ? mean : least);
}

static double depth_of(const double *matrix, const double *position) { return position[0] * matrix[3] + position[1] * matrix[7] + position[2] * matrix[11] + matrix[15]; }

static double unit_of(const Ground *ground, int64_t space, int in_uv, int64_t face, const double *position, const double *matrix) {
    double size = 1;
    if (space == 1) size = 1;
    else if (space == 2 || !matrix) size = uv_scale(ground, face, position);
    else size = 2 * depth_of(matrix, position) / sqrt(matrix[1] * matrix[1] + matrix[5] * matrix[5] + matrix[9] * matrix[9]);
    return in_uv ? size / uv_scale(ground, face, position) : size;
}

/* How far a point moves on its plane when its place in the view moves. */
static double moved_by(const Ground *ground, int64_t face, const double *position, const double *plane, const double *delta, const double *matrix) {
    double moved[3];
    if (!matrix) {
        const int64_t *corner = ground->faces + 3 * face;
        const double *a = ground->uv + 2 * corner[0], *b = ground->uv + 2 * corner[1], *c = ground->uv + 2 * corner[2];
        double e[2] = {b[0] - a[0], b[1] - a[1]}, g[2] = {c[0] - a[0], c[1] - a[1]}, area = e[0] * g[1] - e[1] * g[0];
        double u = (delta[0] * g[1] - delta[1] * g[0]) / area, v = (e[0] * delta[1] - e[1] * delta[0]) / area;
        for (int k = 0; k < 3; k++) {
            double start = ground->positions[3 * corner[0] + k];
            moved[k] = u * (ground->positions[3 * corner[1] + k] - start) + v * (ground->positions[3 * corner[2] + k] - start);
        }
    } else {
        /* The point of the plane that is seen there */
        double rows[2][3], right[2], depth = depth_of(matrix, position), cross[3], other[3], last[3];
        for (int j = 0; j < 2; j++) {
            double target = (position[0] * matrix[j] + position[1] * matrix[4 + j] + position[2] * matrix[8 + j] + matrix[12 + j]) / depth + 2 * delta[j];
            for (int k = 0; k < 3; k++) rows[j][k] = matrix[4 * k + j] - target * matrix[4 * k + 3];
            right[j] = target * matrix[15] - matrix[12 + j] - dots(rows[j], position); /* from the point, which is on the plane */
        }
        for (int k = 0; k < 3; k++) {
            int l = (k + 1) % 3, m = (k + 2) % 3;
            cross[k] = rows[0][l] * rows[1][m] - rows[0][m] * rows[1][l];
            other[k] = rows[1][l] * plane[m] - rows[1][m] * plane[l], last[k] = plane[l] * rows[0][m] - plane[m] * rows[0][l];
        }
        double volume = dots(cross, plane);
        if (fabs(volume) < 1e-9) return 0; /* seen from the side */
        for (int k = 0; k < 3; k++) moved[k] = (right[0] * other[k] + right[1] * last[k]) / volume;
    }
    return sqrt(dots(moved, moved));
}

/* Where a stroke is after a length: its part, the place and the pressure. */
static int64_t along(const Path *path, double here, double *point, double *pressure) {
    int64_t low = 0, high = path->count;
    while (low < high) { /* the first part that starts after */
        int64_t middle = (low + high) / 2;
        if (path->travelled[middle] <= here + 1e-9) low = middle + 1;
        else high = middle;
    }
    int64_t at = low > 0 ? low - 1 : 0;
    double part = between(0, (here - path->travelled[at]) / (path->sizes[at] > 1e-12 ? path->sizes[at] : 1e-12), 1);
    for (int k = 0; k < 2; k++) point[k] = path->points[3 * at + k] + path->steps_to[3 * at + k] * part;
    if (pressure) *pressure = path->points[3 * at + 2] + path->steps_to[3 * at + 2] * part;
    return at;
}

/* The axes, right and up, of a brush whose up goes `towards`, then turned clockwise. */
static void turned(const double *right, const double *up, const double *towards, double angle, double *axes) {
    double x = dots(towards, right), y = dots(towards, up);
    if (x == 0 && y == 0) y = 1;
    angle += atan2(x, y);
    double cosine = cos(angle), sine = sin(angle);
    for (int k = 0; k < 3; k++) axes[k] = cosine * right[k] - sine * up[k], axes[3 + k] = sine * right[k] + cosine * up[k];
    for (int j = 0; j < 2; j++) {
        double length = sqrt(dots(axes + 3 * j, axes + 3 * j));
        for (int k = 0; k < 3; k++) axes[3 * j + k] /= length > 1e-12 ? length : 1e-12;
    }
}

/* The next number of a Tausworthe generator, see spp_brush.Shake. */
static double drawn(uint32_t *state) {
    static const uint32_t used[3] = {0xFFFFFFFEu, 0xFFFFFFF8u, 0xFFFFFFF0u};
    static const int left[3] = {12, 4, 17}, first[3] = {13, 2, 3}, right[3] = {19, 25, 11};
    for (int i = 0; i < 3; i++) state[i] = (state[i] & used[i]) << left[i] ^ (state[i] << first[i] ^ state[i]) >> right[i];
    return (state[0] ^ state[1] ^ state[2]) / 4294967296.0;
}

static const double PI = 3.14159265358979323846;

/* The parts of a stroke, short enough to be straight on the mesh; 0 without memory or with too many. */
static int path_of(const Pen *pen, int64_t count, const double *points, double sample, Path *path) {
    double longest = between(sample / 16, pen->spacing / 4, sample), total = 0;
    for (int64_t i = 0; i < count; i++) {
        double parts = i + 1 < count ? ceil(hypot(points[3 * i + 3] - points[3 * i], points[3 * i + 4] - points[3 * i + 1]) / longest) : 1;
        total += parts > 1 ? parts : 1;
    }
    if (!(total > 0 && total < MOST)) return 0;
    double *all = malloc(((size_t)total + 1) * 9 * sizeof *all);
    if (!all) return 0;
    path->count = (int64_t)total, path->points = all, path->steps_to = all + 3 * path->count, path->travelled = all + 6 * path->count, path->sizes = all + 7 * path->count, path->steps = all + 8 * path->count;
    int64_t at = 0;
    double here = 0;
    for (int64_t i = 0; i < count; i++) {
        double delta[3] = {0, 0, 0}, parts = 1;
        for (int k = 0; k < 3 && i + 1 < count; k++) delta[k] = points[3 * i + 3 + k] - points[3 * i + k];
        parts = ceil(hypot(delta[0], delta[1]) / longest), parts = parts > 1 ? parts : 1;
        for (int64_t j = 0; j < (int64_t)parts && at < path->count; j++, at++) {
            for (int k = 0; k < 3; k++) path->steps_to[3 * at + k] = delta[k] / parts, path->points[3 * at + k] = points[3 * i + k] + delta[k] / parts * j;
            path->travelled[at] = here, path->sizes[at] = hypot(path->steps_to[3 * at], path->steps_to[3 * at + 1]), here += path->sizes[at];
        }
    }
    path->count = at;
    return at > 0;
}

/* The stamps of a stroke, as Surface.follow finds them for many at once: 0 without memory or with too many. limits: SAMPLE, PROBE, and how far to go on where the
   stroke misses the mesh. */
static int follow(const Ground *ground, const Pen *pen, int64_t alignment, int64_t space, const double *matrix, int64_t count, const double *points, const double *limits, int64_t owner, Prints *found) {
    Path path;
    if (!path_of(pen, count, points, limits[0], &path)) return 0;
    int in_uv = alignment == UV, in_view = matrix && (alignment == CAMERA || alignment == VIEW), is_flat = in_uv && !matrix && space != 1;
    const Tree *tree = matrix ? ground->tree : ground->uv_tree;
    double whole = path.travelled[path.count - 1], lengths[2] = {1, 1}, side = 1, eye[3] = {0, 0, 0}, forward[3] = {0, 0, 0};
    int64_t guess = -1;
    if (matrix) {
        for (int k = 0; k < 2; k++) lengths[k] = sqrt(matrix[k] * matrix[k] + matrix[4 + k] * matrix[4 + k] + matrix[8 + k] * matrix[8 + k]);
        double columns[3][3], volume;
        for (int k = 0; k < 3; k++) columns[0][k] = matrix[4 * k], columns[1][k] = matrix[4 * k + 1], columns[2][k] = matrix[4 * k + 3];
        double inverse[3][3]; /* times the volume */
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) {
                const double *a = columns[(j + 1) % 3], *b = columns[(j + 2) % 3];
                inverse[j][k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
            }
        volume = dots(columns[0], inverse[0]);
        side = volume > 0 ? -1 : volume < 0 ? 1 : 0;
        double length = sqrt(dots(columns[2], columns[2]));
        for (int k = 0; k < 3; k++) eye[k] = -(matrix[12] * inverse[0][k] + matrix[13] * inverse[1][k] + matrix[15] * inverse[2][k]) / volume, forward[k] = -columns[2][k] / length;
    }
    for (int64_t i = 0; i < path.count; i++) { /* how far the next stamp of each place is */
        double weights[3], position[3], normal[3], ahead = limits[0];
        int64_t face = is_flat ? -1 : cast_point(tree, matrix, path.points + 3 * i, &guess, weights);
        path.steps[i] = is_flat ? pen->spacing : -limits[2];
        if (face < 0) continue;
        between_corners(ground, face, weights, position, normal);
        double unit = unit_of(ground, space, in_uv, face, position, matrix);
        for (int again = 0; again < 2; again++) {
            double towards[2], moved, length, here = path.travelled[i] + ahead;
            along(&path, here < whole ? here : whole, towards, NULL);
            towards[0] -= path.points[3 * i], towards[1] -= path.points[3 * i + 1];
            length = hypot(towards[0], towards[1]);
            moved = in_uv && !matrix ? length : moved_by(ground, face, position, normal, towards, matrix);
            if (matrix) { /* at least as far as on a plane that faces the camera, the only one for a brush flat on the texture */
                double depth = depth_of(matrix, position), facing = hypot(2 * towards[0] * depth / lengths[0], 2 * towards[1] * depth / lengths[1]);
                moved = in_uv ? facing / uv_scale(ground, face, position) : in_view || !(moved > facing) ? facing : moved;
            }
            path.steps[i] = pen->spacing * unit * length / (moved > 1e-12 ? moved : 1e-12);
            ahead = path.steps[i] * limits[1] > 1e-6 ? path.steps[i] * limits[1] : 1e-6;
        }
    }
    uint32_t states[5][3];
    for (int i = 0; i < 15; i++) states[i / 3][i % 3] = (uint32_t)pen->states[i];
    int is_done = 1;
    int64_t left = MOST - found->count, number = 0;
    for (double here = 0; here <= whole + 1e-6;) {
        if (!left--) { is_done = 0; break; }
        double place[2], pressure, flow = 1, scale = 1, twist = 0, move[2] = {0, 0}, on, ahead[2], behind[2];
        int64_t at = along(&path, here, place, &pressure), hit = -1;
        if (pen->is_shaken) {
            double numbers[5], far;
            for (int i = 0; i < 5; i++) numbers[i] = drawn(states[i]);
            far = 2 * numbers[4] - 1;
            if (pen->is_normal) far = sqrt(-2 * log1p(-drawn(states[4]))) * cos(2 * PI * numbers[4]);
            far *= pen->amounts[3];
            flow = 1 - pen->amounts[0] * (1 - numbers[0]), scale = 1 - pen->amounts[1] * (1 - numbers[1]), twist = pen->amounts[2] * (1 - 2 * numbers[2]);
            move[0] = (pen->is_around ? -cos(PI * numbers[3]) : -1) * far * pen->size * scale, move[1] = (pen->is_around ? -sin(PI * numbers[3]) : 0) * far * pen->size * scale;
        }
        double step = fabs(path.steps[at]);
        on = step * scale * (is_flat || path.steps[at] >= 0 ? pen->smallest + (1 - pen->smallest) * pressure : 1);
        double next = here + (on < 1e-7 ? limits[3] : on < 1e-6 ? 1e-6 : on); /* a pen that does not press jumps, what is not a number ends the stroke */
        /* Where the stroke goes: from half a step before. Nothing is ahead of the last point */
        at -= path.sizes[at] == 0 && at > 0, step = fabs(path.steps[at]);
        along(&path, between(0, here + step * 0.005, whole), ahead, NULL), along(&path, between(0, here - step * 0.5, whole), behind, NULL);
        double heading[2] = {ahead[0] - behind[0], ahead[1] - behind[1]}, across[3] = {1, 0, 0}, up[3] = {0, 1, 0}, moved[3] = {heading[0], heading[1], 0}, ray[3] = {0, 0, 0}, unit = 1;
        Print print = {{place[0], place[1], 0}, {0, 0, 0}, pressure, scale, {0}, flow, 0};
        here = next > here ? next : whole + 1;
        if (!is_flat) {
            double weights[3];
            hit = cast_point(tree, matrix, place, &guess, weights);
            if (hit < 0) continue;
            between_corners(ground, hit, weights, print.position, print.normal);
            unit = unit_of(ground, space, in_uv, hit, print.position, matrix), print.unit = unit * scale;
            if (in_view) {
                for (int k = 0; k < 3; k++) ray[k] = eye[k] - print.position[k];
                double length = sqrt(dots(ray, ray));
                for (int k = 0; k < 3; k++) ray[k] /= length, print.normal[k] = alignment == CAMERA ? ray[k] : forward[k];
            }
            if (!in_uv) { /* the axes follow those of the view; a symmetry mirrors the brush too */
                for (int k = 0; k < 3; k++) across[k] = matrix ? matrix[4 * k] : ground->along_u[3 * hit + k];
                double off = dots(across, print.normal);
                for (int k = 0; k < 3; k++) across[k] -= print.normal[k] * off;
                for (int k = 0; k < 3; k++) up[k] = (print.normal[(k + 1) % 3] * across[(k + 2) % 3] - print.normal[(k + 2) % 3] * across[(k + 1) % 3]) * side;
            }
            heading[0] /= lengths[0], heading[1] /= lengths[1];
            for (int k = 0; k < 3; k++) moved[k] = in_uv || !matrix ? heading[0] * across[k] + heading[1] * up[k] : matrix[4 * k] * heading[0] / lengths[0] + matrix[4 * k + 1] * heading[1] / lengths[1];
            if (in_uv) {
                const int64_t *corner = ground->faces + 3 * hit;
                double inside[3];
                weights_of(ground, hit, print.position, inside);
                for (int k = 0; k < 2; k++) print.position[k] = inside[0] * ground->uv[2 * corner[0] + k] + inside[1] * ground->uv[2 * corner[1] + k] + inside[2] * ground->uv[2 * corner[2] + k];
                print.position[2] = 0;
            }
        }
        turned(across, up, pen->is_led ? moved : up, pen->turn + twist, print.axes);
        if (pen->is_shaken) {
            /* shortcut: on the plane of the stamp, cast it on the mesh again if wide jitters differ */
            double frame[6];
            if (!pen->is_around) {
                turned(across, up, moved, 0, frame);
                for (int k = 0; k < 6; k++) frame[k] *= in_uv || !matrix ? -1 : 1;
            } else
                for (int k = 0; k < 3; k++) frame[k] = in_uv ? -across[k] : print.axes[k], frame[3 + k] = in_uv ? -up[k] : print.axes[3 + k];
            for (int k = 0; k < 3; k++) print.position[k] += (frame[k] * move[0] + frame[3 + k] * move[1]) * unit;
        }
        if (in_view && alignment == VIEW) { /* what is before or behind the stamp is seen along the ray to its centre */
            double facing = dots(ray, print.normal);
            for (int j = 0; j < 2; j++) {
                double off = dots(print.axes + 3 * j, ray) / facing;
                for (int k = 0; k < 3; k++) print.axes[3 * j + k] -= off * print.normal[k];
            }
        }
        if (found->count == found->room) {
            found->room = 2 * found->room + 64;
            if (!grown(&found->prints, found->room, sizeof *found->prints) || !grown(&found->owners, found->room, sizeof *found->owners)) { is_done = 0; break; }
        }
        print.number = (double)number++;
        found->owners[found->count] = owner, found->prints[found->count++] = print;
    }
    free(path.points);
    return is_done;
}

API void free_prints(Prints *prints) {
    if (!prints) return;
    free(prints->prints), free(prints->owners), free(prints);
}

/* The stamps of strokes, each with its pen, its view in `matrices` (or NULL: the UV view) and its points from `starts`: NULL without memory or with
   too many. */
API Prints *follow_strokes(const Ground *ground, int64_t strokes, const Pen *pens, int64_t alignment, int64_t space, const double *matrices, const int64_t *starts, const double *points, const double *limits) {
    Prints *found = calloc(1, sizeof *found);
    for (int64_t i = 0; found && i < strokes; i++)
        if (!follow(ground, pens + i, alignment, space, matrices ? matrices + 16 * i : NULL, starts[i + 1] - starts[i], points + 3 * starts[i], limits, i, found)) free_prints(found), found = NULL;
    return found;
}

API int64_t strokes_version(void) { return VERSION; }
