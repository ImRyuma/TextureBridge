/* What opacity_of, picture_at and paint_texels of strokes.c do, on the graphics card. Change them together: test_spp_brush.py compares both. */
#define SMALL 64
#define RADII 385
#define TEXELS 65
#define FINEST 2.0
#define TANGENT_PLANAR 1
#define TANGENT_WRAP 3
#define VIEW 4

cbuffer Settings : register(b0) {
    int alignment, culling, shape, has_alpha;
    float limit, hardness;
    int shades, has_opacity;
    int is_strongest, texels, first_job, first_near;
    int most_near, colors_from, has_stencil, unused;
};
struct Stamp { float3 centre, normal, right, up; float radius, flow, reach; int alpha, colors; };
StructuredBuffer<float3> points : register(t0);
StructuredBuffer<float3> normals : register(t1);
StructuredBuffer<float> sizes : register(t2);
StructuredBuffer<int> faces : register(t3);
StructuredBuffer<float3> steps : register(t4);
StructuredBuffer<float3> boxes : register(t5);  // of each SMALL texels
StructuredBuffer<Stamp> stamps : register(t6);
StructuredBuffer<float> table : register(t7);
StructuredBuffer<float> pixels : register(t8);
StructuredBuffer<int3> levels : register(t9);    // rows, columns, first pixel
StructuredBuffer<int2> pictures : register(t10); // first level, how many
StructuredBuffer<int3> jobs : register(t11);     // paint: first block, first of its stamps in `near_ones`, how many
StructuredBuffer<int> near_ones : register(t12);
StructuredBuffer<int2> pairs : register(t13);    // cover: stamp, block
StructuredBuffer<float> stencil : register(t14);  // of each texel
RWStructuredBuffer<float> through : register(u0);
RWStructuredBuffer<float> values : register(u1);

float smooth(float t) { t = saturate(t); return t * t * (3 - 2 * t); }

float shape_of(float r) {
    float soft = max(1 - hardness, 1e-3), bell = max(1 - r * r, 0);
    if (shape == 0) return smooth((1 - r) / soft);
    if (shape == 1) return min(smooth((1 - r) / 0.8) / soft, 1);
    if (shape == 2) return min(bell * bell * bell * bell / soft, 1);
    return min(bell / soft, 1);
}

float round_alpha(float r, float width) {
    if (hardness < 0.9 && width < 0.02) return shape_of(r);
    r = min(r * ((RADII - 1) / (1 + FINEST)), RADII - 1.001), width = min(width * ((TEXELS - 1) / FINEST), TEXELS - 1.001);
    int i = (int)r, j = (int)width, at = j * RADII + i;
    r -= i, width -= j;
    return (table[at] * (1 - r) + table[at + 1] * r) * (1 - width) + (table[at + RADII] * (1 - r) + table[at + RADII + 1] * r) * width;
}

float bilinear(int3 level, float a, float b) {
    int rows = level.x, columns = level.y;
    float x = a * columns + 0.5, y = b * rows + 0.5;
    int right = (int)x, down = (int)y;
    x -= right, y -= down;
    int top = level.z + clamp(down - 1, 0, rows - 1) * columns, under = level.z + clamp(down, 0, rows - 1) * columns, left = clamp(right - 1, 0, columns - 1);
    right = clamp(right, 0, columns - 1);
    float first = pixels[top + left] + (pixels[top + right] - pixels[top + left]) * x, second = pixels[under + left] + (pixels[under + right] - pixels[under + left]) * x;
    return first + (second - first) * y;
}

static const float3 SAMPLES[8] = {{-1, -1, 1}, {0, -1, 2}, {-1, 0, 2}, {0, 0, 5}, {1, 0, 2}, {-1, 1, 1}, {0, 1, 2}, {1, 1, 1}};

/* place: across, up; to_right, to_down: how much it changes from pixel to pixel */
float picture_at(int picture, float2 place, float2 to_right, float2 to_down) {
    int2 head = pictures[picture];
    int3 finest = levels[head.x];
    float size = sqrt((float)finest.x * finest.y) / 2 * sqrt(abs(to_right.x * to_down.y - to_right.y * to_down.x)), total = 0;
    if (!(size > 1)) {
        if (!(abs(place.x) <= 1 && abs(place.y) <= 1)) return 0;
        return bilinear(finest, (place.x + 1) / 2, (1 - place.y) / 2);
    }
    float spread = size < 2 ? size - 1 : 1, level = size > 3 ? min(log2(size / 3), (float)(head.y - 1)) : 0;
    int lowest = (int)level;
    float fraction = level - lowest;
    int3 here = levels[head.x + lowest], next = levels[head.x + min(lowest + 1, head.y - 1)];
    [loop] for (int i = 0; i < 8; i++) {
        float2 at = place + SAMPLES[i].x / 3 * spread * to_right - SAMPLES[i].y / 3 * spread * to_down;
        if (!(abs(at.x) <= 1 && abs(at.y) <= 1)) continue;
        at = float2((at.x + 1) / 2, (1 - at.y) / 2);
        float value = bilinear(here, at.x, at.y);
        if (fraction > 0) value += (bilinear(next, at.x, at.y) - value) * fraction;
        total += value * (SAMPLES[i].z / 16);
    }
    return total;
}

struct Place { float2 at, to_right, to_down; };

float opacity_of(Stamp stamp, int texel, inout Place place) {
    float3 d = (points[texel] - stamp.centre) / stamp.radius;
    float square = dot(d, d), reach = stamp.reach / stamp.radius;
    if (!(square < reach * reach)) return 0;
    float facing = dot(normals[texel], stamp.normal);
    if (culling && !(facing > limit - 0.25)) return 0;
    float height = abs(dot(d, stamp.normal)), width = sizes[texel] / stamp.radius * (1 + abs(facing)) / 2, wider = 1;
    bool is_wrapped = alignment == TANGENT_WRAP, has_pictures = has_alpha || shades, has_place = has_pictures || alignment == VIEW;
    if (has_place) place.at = float2(dot(d, stamp.right), dot(d, stamp.up));
    if (has_alpha && !(abs(place.at.x) < 1 + 2 * width && abs(place.at.y) < 1 + 2 * width && height - width < 1)) return 0;
    float across = sqrt(max(square - height * height, 0));
    height = max(height - (is_wrapped || alignment == TANGENT_PLANAR ? width : width / 2), 0);
    if (!(height < 1)) return 0;
    if (is_wrapped) wider = 1 / max(1 - 0.9 * height * height, 1e-3);
    if (has_place) {
        place.at *= wider;
        across = length(place.at);
    } else
        across *= wider;
    if (has_pictures) {
        int face = faces[texel];
        float3 to_right = steps[2 * face], to_down = steps[2 * face + 1];
        place.to_right = float2(dot(to_right, stamp.right), dot(to_right, stamp.up)) / stamp.radius * wider;
        place.to_down = float2(dot(to_down, stamp.right), dot(to_down, stamp.up)) / stamp.radius * wider;
    }
    float opacity;
    if (has_alpha) opacity = picture_at(stamp.alpha, place.at, place.to_right, place.to_down);
    else opacity = round_alpha(across, width);
    opacity *= is_wrapped ? smooth((1 - height) * 5) : 1 - height;
    if (culling) opacity *= smooth(0.5 + 2 * (facing - limit));
    opacity *= stamp.flow;
    if (has_stencil) opacity *= stencil[texel];
    return opacity > 1e-6 ? opacity : 0;
}

bool is_near(Stamp stamp, int block) {
    float3 away = max(max(boxes[2 * block] - stamp.centre, stamp.centre - boxes[2 * block + 1]), 0);
    return dot(away, away) <= stamp.reach * stamp.reach * 1.0001;
}

/* A group for each SMALL texels: the stamps from `first_near` of their job, over those before. */
[numthreads(SMALL, 1, 1)] void paint(uint3 group : SV_GroupID, uint3 id : SV_GroupThreadID) {
    int3 job = jobs[first_job + group.x / SMALL];
    int block = job.x + group.x % SMALL, texel = block * SMALL + id.x, at = (first_job * SMALL + group.x) * SMALL + id.x, k;
    if (texel >= texels) return;
    float left = 1, mine[4] = {0, 0, 0, 0};
    if (first_near) {
        left = through[at];
        for (k = 0; k < shades; k++) mine[k] = values[at * shades + k];
    }
    int end = min(job.z, first_near + most_near);
    [loop] for (int i = first_near; i < end; i++) {
        if (!shades && left <= 1e-6) break;
        Stamp stamp = stamps[near_ones[job.y + i]];
        if (!is_near(stamp, block)) continue;
        Place place = (Place)0;
        float opacity = opacity_of(stamp, texel, place);
        if (!(opacity > 0)) continue;
        if (has_opacity) opacity *= picture_at(colors_from + stamp.colors + shades, place.at, place.to_right, place.to_down);
        float kept = opacity < 1 ? 1 - opacity : 0;
        [loop] for (k = 0; k < shades; k++) mine[k] = mine[k] * kept + (1 - kept) * picture_at(colors_from + stamp.colors + k, place.at, place.to_right, place.to_down);
        left = is_strongest ? min(left, kept) : left * kept;
    }
    through[at] = left;
    for (k = 0; k < shades; k++) values[at * shades + k] = mine[k];
}

/* A group for each pair: what the stamp leaves on the texels of the block. */
[numthreads(SMALL, 1, 1)] void cover(uint3 group : SV_GroupID, uint3 id : SV_GroupThreadID) {
    int2 pair = pairs[first_job + group.x];
    int texel = pair.y * SMALL + id.x;
    Place place = (Place)0;
    through[group.x * SMALL + id.x] = texel < texels ? opacity_of(stamps[pair.x], texel, place) : 0;
}
