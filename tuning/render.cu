// Offline snow renderer. Reads frames/frame_XXXX.bin written by the solver and
// writes render/frame_XXXX.png. Everything except file I/O runs on the GPU.
//
// Method (screen-space surface rendering):
//   1. splat particles as spheres into a camera depth buffer
//   2. splat them into a shadow map from the sun's point of view
//   3. bilateral-smooth the camera depth so the particles read as one surface
//   4. per pixel: normal from depth, sun + sky lighting, soft shadow,
//      ambient occlusion, sparkle; ground plane and sky behind
//
// Usage: render [frames_dir] [out_dir] [radius] [lump] [smooth_r] [smooth_n] [smooth_z] [box_x]
#include "../src/scene.h"
#include <cstdlib>
#include <cuda_runtime.h>
#include <zlib.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>

// ---------------------------------------------------------------- vector math
#define HD __host__ __device__ inline
HD float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
HD float3 operator*(float3 a, float s)  { return make_float3(a.x * s, a.y * s, a.z * s); }
HD float  dot(float3 a, float3 b)       { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float3 normalize(float3 a) { return a * (1.0f / sqrtf(fmaxf(dot(a, a), 1e-20f))); }
HD float3 mix(float3 a, float3 b, float t) { return a * (1.0f - t) + b * t; }
HD float  saturate(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

// ---------------------------------------------------------------- scene setup
struct Camera {
    float3 eye, right, up, fwd;
    float  focal;       // pixels
    int    W, H;        // internal (supersampled) resolution
};

struct Light {
    float3 dir;         // unit vector pointing towards the sun
    float3 right, up, center;
    float  half;        // half-width of the orthographic shadow frustum
    int    res;
};

struct Look {
    float  radius   = 0.003f;    // particle radius (world units), about 1.15x the particle spacing
    float  lump     = 1.1f;      // per-particle size variation: radius * (0.75 + lump * random)
    int    smooth_r = 0;         // bilateral depth blur: radius in supersampled pixels (0: from particle size),
    int    smooth_n = 3;         //   number of passes,
    float  sparkle  = 0.0f;      // strength of the ice-facet sparkles (0: off)
    float  smooth_z = 0.0f;      //   and depth tolerance in world units (0: from particle size)
    float powder = 0.0f;            // powder mode threshold; 0 = off (set from the command line)
    float  ground_y = 0.040f;    // where resting particles sit on the solver floor
    float  dom_lo   = 0.047f;    // solver wall positions, for drawing the floor tile
    float  dom_hi   = 0.953f;
    float  box_x    = 1.0f;      // length of the solver box along x (its floor tile is box_x by box_z)
    float  box_z    = 1.0f;      // depth of the solver box along z
    float  wall_x   = 0.0f;      // draw the far wall as a plane at this x (0 = no wall drawn)
    int      nobs     = 0;       // solid obstacles from the scene file (SCENE_FILE=PATH)
    Obstacle obs[MAX_OBSTACLES];
    float3 stone    = {0.30f, 0.31f, 0.33f};    // obstacle colour: dark grey, like wet stone or concrete
    float3 snow     = {0.78f, 0.84f, 0.93f};    // wet snow is a little darker and bluer than dry
    float3 ground   = {0.20f, 0.26f, 0.36f};
    float3 sun      = {1.95f, 1.80f, 1.55f};   // warm key light
    float3 sky      = {0.40f, 0.52f, 0.80f};   // cool fill: gives snow its blue shadows
    float3 horizon  = {0.62f, 0.74f, 0.90f};
    float3 zenith   = {0.16f, 0.36f, 0.75f};
};

static const float NO_HIT = 1e30f;

// ---------------------------------------------------------------- kernels
__global__ void fill_kernel(float* buf, int n, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = v;
}

// Positive floats order the same as their bit patterns, so atomicMin on the
// bits gives a lock-free depth test.
__device__ inline void depth_min(float* buf, int idx, float z) {
    atomicMin((unsigned int*)&buf[idx], __float_as_uint(z));
}

// Loose snow should read as fine grains, not beads. Count each particle's
// neighbours on a coarse grid; particles with few neighbours are drawn smaller.
struct DGrid { int nx, ny, nz; float cell; };
__device__ inline int dcell(const DGrid& g, float3 p, int ox, int oy, int oz) {
    int x = min(max((int)(p.x / g.cell) + ox, 0), g.nx - 1);
    int y = min(max((int)(p.y / g.cell) + oy, 0), g.ny - 1);
    int z = min(max((int)(p.z / g.cell) + oz, 0), g.nz - 1);
    return (z * g.ny + y) * g.nx + x;
}
__global__ void dcount_kernel(const float3* pos, int count, DGrid g, int* cells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomicAdd(&cells[dcell(g, pos[i], 0, 0, 0)], 1);
}
__global__ void dgather_kernel(const float3* pos, int count, DGrid g, const int* cells, int* nb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int n = 0;
    for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b) for (int c = -1; c <= 1; ++c)
        n += cells[dcell(g, pos[i], a, b, c)];
    nb[i] = n;
}
//
// Powder mode (powder > 0) sorts particles into two groups instead of scaling
// them gradually. A particle with enough neighbours is part of a clump and is
// drawn full size into the smoothed surface (rs = 1). A particle with few
// neighbours is powder: it is drawn as a tiny, unsmoothed, matte grain
// (rs = min_scale), and only a fraction `keep` of the powder is drawn at all,
// so a one-grain-deep layer shows the ground between grains instead of closing
// up into a sheet. rs = -1 marks a particle that is not drawn.
__global__ void dscale_kernel(const int* nb, int count, float ref, float min_scale, float powder, float keep, float lone, float* rs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    // Lone particles: with too few neighbours (as a fraction of packed snow) a
    // particle is not drawn at all. Every other particle is drawn the same.
    if (lone > 0.0f && nb[i] < lone * ref) { rs[i] = -1.0f; return; }
    float t = saturate((nb[i] / ref - 0.12f) / 0.45f);
    t = t * t * (3.0f - 2.0f * t);
    if (powder > 0.0f) {
        if (t >= powder) { rs[i] = 1.0f; return; }
        unsigned int h = (unsigned int)i * 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        // Thin the powder more where it is densest, so the middle of a splat opens up too.
        float k = keep * (1.0f - 0.5f * t / powder);
        rs[i] = ((h & 0xFFFF) / 65535.0f < k) ? min_scale : -1.0f;
        return;
    }
    rs[i] = min_scale + (1.0f - min_scale) * t;
}
__device__ inline bool skip_class(float rs, int cls) {     // cls 0: all, 1: clumps only, 2: powder only
    return rs <= 0.0f || (cls == 1 && rs < 0.999f) || (cls == 2 && rs >= 0.999f);
}
__global__ void min_kernel(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = fminf(a[i], b[i]);
}

__global__ void splat_camera_kernel(const float3* pos, const float* rs, int count, Camera c, float r, float lump, float* depth, int cls) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || skip_class(rs[i], cls)) return;

    float3 d = pos[i] - c.eye;
    float  z = dot(d, c.fwd);
    if (z < 0.05f) return;
    float cx = c.W * 0.5f + c.focal * dot(d, c.right) / z;
    float cy = c.H * 0.5f - c.focal * dot(d, c.up) / z;
    // Vary the size per particle so the surface is lumpy like packed snow
    // instead of perfectly flat; keyed on the index so it moves with the material.
    unsigned int hsh = (unsigned int)i * 2654435761u; hsh ^= hsh >> 15; hsh *= 0x2c1b3c6du; hsh ^= hsh >> 12;
    r *= (0.75f + lump * ((hsh & 0xFFFF) / 65535.0f)) * rs[i];
    float rp = c.focal * r / z;                       // radius in pixels

    int x0 = max(0, (int)floorf(cx - rp)), x1 = min(c.W - 1, (int)ceilf(cx + rp));
    int y0 = max(0, (int)floorf(cy - rp)), y1 = min(c.H - 1, (int)ceilf(cy + rp));
    for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x) {
        float dx = (x + 0.5f - cx) / rp, dy = (y + 0.5f - cy) / rp;
        float d2 = dx * dx + dy * dy;
        if (d2 > 1.0f) continue;
        depth_min(depth, y * c.W + x, z - r * sqrtf(1.0f - d2));   // front of the sphere
    }
}

// Second pass over the same spheres: record which particle won each pixel, so
// shading can attach grain and sparkle to the snow itself instead of to space.
__global__ void splat_id_kernel(const float3* pos, const float* rs, int count, Camera c, float r, float lump,
                                const float* depth, int* ids, int cls) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || skip_class(rs[i], cls)) return;

    float3 d = pos[i] - c.eye;
    float  z = dot(d, c.fwd);
    if (z < 0.05f) return;
    float cx = c.W * 0.5f + c.focal * dot(d, c.right) / z;
    float cy = c.H * 0.5f - c.focal * dot(d, c.up) / z;
    unsigned int hsh = (unsigned int)i * 2654435761u; hsh ^= hsh >> 15; hsh *= 0x2c1b3c6du; hsh ^= hsh >> 12;
    r *= (0.75f + lump * ((hsh & 0xFFFF) / 65535.0f)) * rs[i];
    float rp = c.focal * r / z;

    int x0 = max(0, (int)floorf(cx - rp)), x1 = min(c.W - 1, (int)ceilf(cx + rp));
    int y0 = max(0, (int)floorf(cy - rp)), y1 = min(c.H - 1, (int)ceilf(cy + rp));
    for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x) {
        float dx = (x + 0.5f - cx) / rp, dy = (y + 0.5f - cy) / rp;
        float d2 = dx * dx + dy * dy;
        if (d2 > 1.0f) continue;
        float zs = z - r * sqrtf(1.0f - d2);
        if (fabsf(zs - depth[y * c.W + x]) <= 2e-6f * z) ids[y * c.W + x] = i;
    }
}

__global__ void splat_shadow_kernel(const float3* pos, const float* rs, int count, Light l, float r, float* sdepth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || rs[i] <= 0.0f) return;

    float3 d  = pos[i] - l.center;
    float  t  = 10.0f - dot(d, l.dir);                // distance from the sun plane (> 0)
    float  cx = (dot(d, l.right) / l.half + 1.0f) * 0.5f * l.res;
    float  cy = (dot(d, l.up)    / l.half + 1.0f) * 0.5f * l.res;
    r *= rs[i];
    float  rp = r / l.half * 0.5f * l.res;

    int x0 = max(0, (int)floorf(cx - rp)), x1 = min(l.res - 1, (int)ceilf(cx + rp));
    int y0 = max(0, (int)floorf(cy - rp)), y1 = min(l.res - 1, (int)ceilf(cy + rp));
    for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x) {
        float dx = (x + 0.5f - cx) / rp, dy = (y + 0.5f - cy) / rp;
        if (dx * dx + dy * dy > 1.0f) continue;
        depth_min(sdepth, y * l.res + x, t - r);
    }
}

// Bilateral blur of the depth buffer: merges the sphere bumps into a soft
// surface without smearing across silhouettes.
__global__ void smooth_kernel(const float* in, float* out, int W, int H, int radius, float sigma_z,
                              int dir_x, int dir_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float z = in[y * W + x];
    if (z >= NO_HIT * 0.5f) { out[y * W + x] = z; return; }

    // One axis per call (horizontal, then vertical), so a wide blur stays cheap.
    float sum = 0.0f, wsum = 0.0f;
    float inv_s = 1.0f / (2.0f * radius * radius * 0.25f);
    float inv_z = 1.0f / (2.0f * sigma_z * sigma_z);
    for (int i = -radius; i <= radius; ++i) {
        int xx = min(max(x + i * dir_x, 0), W - 1), yy = min(max(y + i * dir_y, 0), H - 1);
        float zn = in[yy * W + xx];
        if (zn >= NO_HIT * 0.5f) continue;
        float dz = zn - z;
        float w  = expf(-(i * i) * inv_s - dz * dz * inv_z);
        sum += w * zn; wsum += w;
    }
    out[y * W + x] = sum / wsum;
}

__device__ inline float3 pixel_ray(const Camera& c, float x, float y) {
    // Unnormalised, with unit length along fwd, so eye + ray * z has depth z.
    return c.fwd + c.right * ((x - c.W * 0.5f) / c.focal) + c.up * ((c.H * 0.5f - y) / c.focal);
}

__device__ inline float hash3(float3 p) {
    unsigned int h = (unsigned int)(int)floorf(p.x) * 73856093u
                   ^ (unsigned int)(int)floorf(p.y) * 19349663u
                   ^ (unsigned int)(int)floorf(p.z) * 83492791u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return (h & 0xFFFFFF) / 16777216.0f;
}

// Smooth 3D value noise in [0, 1], and its gradient: used to give the snow
// surface a fine grain that the smoothed depth buffer no longer has.
__device__ float vnoise(float3 p) {
    float3 i = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    float3 f = p - i;
    f = make_float3(f.x * f.x * (3 - 2 * f.x), f.y * f.y * (3 - 2 * f.y), f.z * f.z * (3 - 2 * f.z));
    float v = 0.0f;
    for (int c = 0; c < 8; ++c) {
        float3 o = make_float3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        float  w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y) * (o.z ? f.z : 1 - f.z);
        v += w * hash3(i + o);
    }
    return v;
}
__device__ float3 vnoise_grad(float3 p) {
    const float e = 0.35f;
    return make_float3(vnoise(p + make_float3(e, 0, 0)) - vnoise(p - make_float3(e, 0, 0)),
                       vnoise(p + make_float3(0, e, 0)) - vnoise(p - make_float3(0, e, 0)),
                       vnoise(p + make_float3(0, 0, e)) - vnoise(p - make_float3(0, 0, e)));
}

// Fraction of the sun visible from P (percentage-closer filtering).
__device__ float sun_visibility(const float* sdepth, const Light& l, float3 P, float bias) {
    float3 d  = P - l.center;
    float  t  = 10.0f - dot(d, l.dir);
    float  fx = (dot(d, l.right) / l.half + 1.0f) * 0.5f * l.res;
    float  fy = (dot(d, l.up)    / l.half + 1.0f) * 0.5f * l.res;
    float lit = 0.0f;
    for (int j = -3; j <= 3; ++j)
    for (int i = -3; i <= 3; ++i) {
        int x = (int)(fx + i * 1.3f), y = (int)(fy + j * 1.3f);
        if (x < 0 || y < 0 || x >= l.res || y >= l.res) { lit += 1.0f; continue; }
        lit += (t <= sdepth[y * l.res + x] + bias) ? 1.0f : 0.0f;
    }
    return lit / 49.0f;
}

// Obstacles are drawn by sphere tracing their signed distance.
// Distance along the unit direction dir to the first obstacle surface (NO_HIT if none).
__device__ float obstacle_hit(const Look& k, float3 o, float3 dir) {
    if (k.nobs == 0) return NO_HIT;
    float s = 0.0f;
    for (int it = 0; it < 160; ++it) {
        float3 q = o + dir * s;
        float nx, ny, nz;
        const float d = scene_sdf(k.obs, k.nobs, q.x, q.y, q.z, &nx, &ny, &nz);
        if (d < 2e-4f) return s;
        s += d;
        if (s > 30.0f) break;
    }
    return NO_HIT;
}

// Soft shadow from the obstacles: 1 = sun fully visible from P.
__device__ float obstacle_shadow(const Look& k, float3 P, float3 sun_dir) {
    if (k.nobs == 0) return 1.0f;
    float res = 1.0f, t = 0.004f;
    for (int it = 0; it < 96; ++it) {
        float3 q = P + sun_dir * t;
        float nx, ny, nz;
        const float d = scene_sdf(k.obs, k.nobs, q.x, q.y, q.z, &nx, &ny, &nz);
        if (d < 1e-4f) return 0.0f;
        res = fminf(res, 10.0f * d / t);
        t += fminf(fmaxf(d, 0.002f), 0.08f);
        if (t > 4.0f) break;
    }
    return saturate(res);
}

__device__ float3 sky_color(const Look& k, float3 dir) {
    float t = saturate(dir.y * 2.5f);
    return mix(k.horizon, k.zenith, powf(t, 0.6f));
}

__device__ float3 shade_sample(const float* depth, const float* sdepth, const int* ids, const float3* pos, const float* rs,
                               const Camera& c, const Light& l, const Look& k, int x, int y, float* glint) {
    float3 ray  = pixel_ray(c, x + 0.5f, y + 0.5f);
    float3 rdir = normalize(ray);
    float  z    = depth[y * c.W + x];

    float zg = (ray.y < -1e-5f) ? (k.ground_y - c.eye.y) / ray.y : NO_HIT;   // ground hit

    // far wall (optional): a plane facing -x, from the floor up to y = 1
    float zw = NO_HIT;
    if (k.wall_x > 0.0f && ray.x > 1e-5f) {
        float  t  = (k.wall_x - c.eye.x) / ray.x;
        float3 Pw = c.eye + ray * t;
        if (Pw.y > k.ground_y && Pw.y < 1.0f && Pw.z > k.dom_lo && Pw.z < k.box_z - k.dom_lo) zw = t;
    }

    // obstacles: hit distance along the unit ray, converted to depth along the view axis
    float zo = NO_HIT;
    {
        const float s = obstacle_hit(k, c.eye, rdir);
        if (s < NO_HIT * 0.5f) zo = s / sqrtf(dot(ray, ray));
    }

    // ---- sky
    if (z >= NO_HIT * 0.5f && zg >= NO_HIT * 0.5f && zw >= NO_HIT * 0.5f && zo >= NO_HIT * 0.5f) return sky_color(k, rdir);

    // ---- obstacle: matte stone, lit by the sun (shadowed by snow and by itself) and the sky
    if (zo < z && zo < zg && zo < zw) {
        float3 P = c.eye + ray * zo;
        float nx, ny, nz;
        scene_sdf(k.obs, k.nobs, P.x, P.y, P.z, &nx, &ny, &nz);
        float3 n = normalize(make_float3(nx, ny, nz));
        float vis = sun_visibility(sdepth, l, P + n * 0.004f, 0.006f) * obstacle_shadow(k, P + n * 0.003f, l.dir);
        float ndl = saturate(dot(n, l.dir));
        float3 col = k.stone * (k.sun * (ndl * vis) + k.sky * (0.55f + 0.35f * n.y));
        float fog = 1.0f - expf(-0.035f * zo * sqrtf(dot(ray, ray)));
        return mix(col, k.horizon, saturate(fog));
    }

    // ---- wall: faces away from the sun, so it is lit by the sky only
    if (zw < z && zw < zg) {
        float3 col = k.ground * (k.sky * 0.62f);
        float  fog = 1.0f - expf(-0.035f * zw * sqrtf(dot(ray, ray)));
        return mix(col, k.horizon, saturate(fog));
    }

    // ---- ground
    if (zg < z) {
        float3 P   = c.eye + ray * zg;
        float  vis = sun_visibility(sdepth, l, P, 0.004f) * obstacle_shadow(k, P + make_float3(0.0f, 0.002f, 0.0f), l.dir);
        bool inside = P.x > k.dom_lo && P.x < k.box_x - k.dom_lo && P.z > k.dom_lo && P.z < k.box_z - k.dom_lo;
        float3 alb = inside ? k.ground : k.ground * 0.6f;
        // contact darkening: snow close to this point of the ground blocks some sky
        float occ = 0.0f, occ_r = c.focal * 0.05f / zg;
        for (int s = 0; s < 16; ++s) {
            float a  = s * 2.39996f, rr = occ_r * sqrtf((s + 0.5f) / 16.0f);
            int sx = min(max(x + (int)(cosf(a) * rr), 0), c.W - 1);
            int sy = min(max(y + (int)(sinf(a) * rr), 0), c.H - 1);
            float d = depth[sy * c.W + sx];
            if (d < NO_HIT * 0.5f && fabsf(d - zg) < 0.10f) occ += 1.0f;
        }
        float3 col = alb * (k.sun * (l.dir.y * vis) + k.sky * (0.75f * (1.0f - 0.45f * occ / 16.0f)));
        float  fog = 1.0f - expf(-0.035f * zg * sqrtf(dot(ray, ray)));
        return mix(col, k.horizon, saturate(fog));
    }

    // ---- snow
    float3 P = c.eye + ray * z;

    // normal from depth: on each axis use the neighbour closer in depth
    float zl = depth[y * c.W + max(x - 1, 0)],       zr = depth[y * c.W + min(x + 1, c.W - 1)];
    float zu = depth[max(y - 1, 0) * c.W + x],       zd = depth[min(y + 1, c.H - 1) * c.W + x];
    float3 ddx = (fabsf(zr - z) < fabsf(z - zl))
               ? (c.eye + pixel_ray(c, x + 1.5f, y + 0.5f) * zr) - P
               : P - (c.eye + pixel_ray(c, x - 0.5f, y + 0.5f) * zl);
    float3 ddy = (fabsf(zd - z) < fabsf(z - zu))
               ? (c.eye + pixel_ray(c, x + 0.5f, y + 1.5f) * zd) - P
               : P - (c.eye + pixel_ray(c, x + 0.5f, y - 0.5f) * zu);
    float3 n = normalize(cross(ddy, ddx));
    float3 v = rdir * -1.0f;
    if (dot(n, v) < 0.0f) n = n * -1.0f;

    // screen-space ambient occlusion: darkens crevices and contact areas
    float occ = 0.0f;
    float ao_r = c.focal * 0.035f / z;
    for (int s = 0; s < 20; ++s) {
        float a  = s * 2.39996f;                       // golden-angle spiral
        float rr = ao_r * sqrtf((s + 0.5f) / 20.0f);
        int sx = min(max(x + (int)(cosf(a) * rr), 0), c.W - 1);
        int sy = min(max(y + (int)(sinf(a) * rr), 0), c.H - 1);
        float dz = z - depth[sy * c.W + sx];           // > 0: neighbour is in front
        if (dz > 0.002f && dz < 0.08f) occ += saturate(dz / 0.015f);
    }
    float ao = 1.0f - 0.50f * occ / 20.0f;

    // Material coordinates: position relative to the particle drawn at this
    // pixel, plus a per-particle offset. Grain and sparkle are looked up here,
    // so they travel with the snow instead of sliding across it.
    float3 m = P;
    int id = ids[y * c.W + x];
    if (id >= 0) {
        unsigned int sd = (unsigned int)id * 747796405u + 2891336453u; sd ^= sd >> 16; sd *= 0x7feb352du; sd ^= sd >> 15;
        m = (P - pos[id]) + make_float3((float)(sd & 1023), (float)((sd >> 10) & 1023), (float)((sd >> 20) & 1023)) * 0.01f;
    }

    // Powder grains are a pixel or two across, so a normal taken from the
    // depth buffer is noise. Light them as dry, matte specks facing mostly up.
    const bool powder = k.powder > 0.0f && id >= 0 && rs[id] < 0.999f;
    if (powder) n = normalize(n * 0.35f + make_float3(0.0f, 1.0f, 0.0f));

    // fine grain: two scales of noise tilt the normal slightly
    float3 n_smooth = n;
    if (!powder) n = normalize(n + vnoise_grad(m * 260.0f) * 0.13f + vnoise_grad(m * 900.0f) * 0.09f);

    // Snow scatters light inside itself, so shadows on it are never black: a
    // shadowed or back-facing patch still glows with blue light from within.
    float vis  = sun_visibility(sdepth, l, P + n_smooth * 0.004f, 0.014f) * obstacle_shadow(k, P + n_smooth * 0.004f, l.dir);
    float ndl  = saturate((dot(n, l.dir) + 0.35f) / 1.35f);   // wrapped: light bleeds round the terminator
    float lit  = ndl * (0.12f + 0.88f * vis);
    float skyw = 0.60f + 0.40f * n.y;
    float3 scatter = make_float3(0.20f, 0.36f, 0.72f) * (0.55f * (1.0f - lit) * (0.5f + 0.5f * ao));

    float3 col = k.snow * (k.sun * lit + k.sky * (skyw * ao) + scatter);
    col = col + k.snow * k.ground * (0.10f * saturate(-n.y) * ao);         // bounce off the ground

    // Wet surface: a thin film of meltwater over the snow. It mirrors the sun as
    // a tight bright highlight on the smooth shape and a broader glisten that the
    // grain breaks up, and it reflects more sky the more edge-on it is seen.
    float3 h    = normalize(l.dir + v);
    float  ndh  = saturate(dot(n, h));
    float  ndhs = saturate(dot(n_smooth, h));
    float  fres = 0.04f + 0.96f * powf(1.0f - saturate(dot(n_smooth, v)), 5.0f);
    const float wet = powder ? 0.0f : 1.0f;                  // powder is dry: no film, no mirror
    col = col + k.sun * (wet * vis * (1.15f * powf(ndhs, 180.0f) + 0.65f * powf(ndh, 50.0f) + 0.12f * powf(ndh, 10.0f)));
    float3 refl = sky_color(k, normalize(rdir - n_smooth * (2.0f * dot(rdir, n_smooth))));
    col = col + refl * (wet * 1.2f * fres * ao);
    if (powder) { col = col * 1.12f; return col; }

    // sparkle: the surface is covered in tiny ice facets, each tilted at random.
    // The few that happen to mirror the sun straight into the camera flash white.
    float3 q  = m * 1500.0f;                                   // one facet per ~0.7 mm
    float3 fn = normalize(n_smooth + make_float3(hash3(q) - 0.5f, hash3(q + make_float3(17.3f, 0, 0)) - 0.5f,
                                                 hash3(q + make_float3(0, 41.7f, 0)) - 0.5f) * 1.8f);
    float  fa = dot(fn, h);
    if (fa > 0.9990f)
        *glint += k.sparkle * vis * saturate(dot(n_smooth, l.dir) * 3.0f)
                * (0.5f + 1.5f * hash3(q + make_float3(0, 0, 73.1f))) * saturate((fa - 0.9990f) / 0.0006f);

    return col;
}

__global__ void shade_kernel(const float* depth, const float* sdepth, const int* ids, const float3* pos, const float* rs,
                             Camera c, Light l, Look k, int ss, int outW, int outH,
                             unsigned char* rgb, float* glint) {
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;
    if (X >= outW || Y >= outH) return;

    float3 acc = make_float3(0, 0, 0);
    float  g   = 0.0f;
    for (int j = 0; j < ss; ++j)
    for (int i = 0; i < ss; ++i) {
        float3 col = shade_sample(depth, sdepth, ids, pos, rs, c, l, k, X * ss + i, Y * ss + j, &g);
        // tone map per sample; exposure leaves headroom above sunlit snow for the sparkles
        col = make_float3(1.0f - expf(-col.x * 0.74f), 1.0f - expf(-col.y * 0.74f), 1.0f - expf(-col.z * 0.74f));
        acc = acc + col;
    }
    acc = acc * (1.0f / (ss * ss));
    glint[Y * outW + X] = g / (ss * ss);

    unsigned char* o = &rgb[3 * (Y * outW + X)];
    o[0] = (unsigned char)(255.0f * powf(saturate(acc.x), 1.0f / 2.2f) + 0.5f);
    o[1] = (unsigned char)(255.0f * powf(saturate(acc.y), 1.0f / 2.2f) + 0.5f);
    o[2] = (unsigned char)(255.0f * powf(saturate(acc.z), 1.0f / 2.2f) + 0.5f);
}

// Add the sparkles on top of the image: a bright core plus a small soft halo,
// the way a camera lens blooms around a point of light.
__global__ void sparkle_kernel(const float* glint, int W, int H, unsigned char* rgb) {
    int X = blockIdx.x * blockDim.x + threadIdx.x;
    int Y = blockIdx.y * blockDim.y + threadIdx.y;
    if (X >= W || Y >= H) return;

    float halo = 0.0f, wsum = 0.0f;
    for (int j = -3; j <= 3; ++j)
    for (int i = -3; i <= 3; ++i) {
        int xx = min(max(X + i, 0), W - 1), yy = min(max(Y + j, 0), H - 1);
        float w = expf(-(i * i + j * j) / (2.0f * 1.3f * 1.3f));
        halo += w * glint[yy * W + xx]; wsum += w;
    }
    float add = 1.8f * glint[Y * W + X] + 2.2f * halo / wsum;
    const float tint[3] = {1.0f, 0.98f, 0.93f};
    unsigned char* o = &rgb[3 * (Y * W + X)];
    for (int ch = 0; ch < 3; ++ch)
        o[ch] = (unsigned char)fminf(255.0f, o[ch] + 255.0f * add * tint[ch]);
}

// ---------------------------------------------------------------- PNG output
static void png_chunk(FILE* f, const char* type, const unsigned char* data, unsigned len) {
    unsigned char hdr[8] = {(unsigned char)(len >> 24), (unsigned char)(len >> 16),
                            (unsigned char)(len >> 8), (unsigned char)len,
                            (unsigned char)type[0], (unsigned char)type[1],
                            (unsigned char)type[2], (unsigned char)type[3]};
    std::fwrite(hdr, 1, 8, f);
    if (len) std::fwrite(data, 1, len, f);
    unsigned long crc = crc32(0L, hdr + 4, 4);
    if (len) crc = crc32(crc, data, len);
    unsigned char c[4] = {(unsigned char)(crc >> 24), (unsigned char)(crc >> 16),
                          (unsigned char)(crc >> 8), (unsigned char)crc};
    std::fwrite(c, 1, 4, f);
}

static bool write_png(const std::string& path, const unsigned char* rgb, int W, int H) {
    std::vector<unsigned char> raw((size_t)H * (3 * W + 1));
    for (int y = 0; y < H; ++y) {
        raw[(size_t)y * (3 * W + 1)] = 0;                               // filter: none
        std::memcpy(&raw[(size_t)y * (3 * W + 1) + 1], rgb + (size_t)y * 3 * W, 3 * W);
    }
    uLongf clen = compressBound(raw.size());
    std::vector<unsigned char> comp(clen);
    if (compress2(comp.data(), &clen, raw.data(), raw.size(), 4) != Z_OK) return false;

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const unsigned char sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::fwrite(sig, 1, 8, f);
    unsigned char ihdr[13] = {(unsigned char)(W >> 24), (unsigned char)(W >> 16), (unsigned char)(W >> 8), (unsigned char)W,
                              (unsigned char)(H >> 24), (unsigned char)(H >> 16), (unsigned char)(H >> 8), (unsigned char)H,
                              8, 2, 0, 0, 0};                           // 8-bit RGB
    png_chunk(f, "IHDR", ihdr, 13);
    png_chunk(f, "IDAT", comp.data(), (unsigned)clen);
    png_chunk(f, "IEND", nullptr, 0);
    std::fclose(f);
    return true;
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
    std::string in_dir  = argc > 1 ? argv[1] : "frames";
    std::string out_dir = argc > 2 ? argv[2] : "render";
    mkdir(out_dir.c_str(), 0755);

    const int outW = 1280, outH = 720, ss = 2;      // 2x2 supersampling
    Look look;
    if (argc > 3) look.radius = (float)std::atof(argv[3]);   // particle radius override
    if (argc > 4) look.lump     = (float)std::atof(argv[4]);
    if (argc > 5) look.smooth_r = std::atoi(argv[5]);
    if (argc > 6) look.smooth_n = std::atoi(argv[6]);
    if (argc > 7) look.smooth_z = (float)std::atof(argv[7]);
    if (argc > 8) look.box_x    = (float)std::atof(argv[8]);
    float grain = argc > 9 ? (float)std::atof(argv[9]) : 0.4f;   // size of isolated particles relative to packed ones
    float powder = argc > 10 ? (float)std::atof(argv[10]) : 0.0f; // powder mode: neighbour level below which a particle is powder (0 = off)
    look.powder = powder;
    float lone = argc > 12 ? (float)std::atof(argv[12]) : 0.0f;   // remove particles with fewer neighbours than this fraction of packed snow (0 = off)
    if (argc > 13) look.box_z = (float)std::atof(argv[13]);
    float keep   = argc > 11 ? (float)std::atof(argv[11]) : 0.6f; // fraction of powder particles drawn

    Camera cam;
    cam.W = outW * ss; cam.H = outH * ss;
    // Framed for the unit box; a longer box moves the camera back and up to keep all of it in view.
    const float ez = look.box_z - 1.0f;                       // a deeper box: further back and higher
    const float extra = fmaxf(look.box_x - 1.0f, 0.9f * ez);
    cam.eye = make_float3(0.5f * look.box_x + 0.38f, 0.60f + 0.15f * extra + 0.45f * ez, 0.5f * look.box_z + 1.95f * (1.0f + 0.5f * extra) + 0.5f * ez);
    float3 target = make_float3(0.5f * look.box_x, 0.29f - 0.03f * extra - 0.12f * ez, 0.5f * look.box_z);
    if (argc > 14) look.wall_x = (float)std::atof(argv[14]);
    SceneSpec scene;
    float frame_time = 1.0f / 60.0f;                          // simulated seconds per frame (moving obstacles)
    if (const char* sf = std::getenv("SCENE_FILE")) {          // draw the scene file's obstacles
        std::string err;
        if (!read_scene(sf, scene, err)) { std::printf("%s\n", err.c_str()); return 1; }
        look.nobs = (int)scene.obstacles.size();
        for (int i = 0; i < look.nobs; ++i) look.obs[i] = scene.obstacles[i];
        if (FILE* ft = std::fopen((in_dir + "/frame_time.txt").c_str(), "r")) {   // written by the simulator
            if (std::fscanf(ft, "%f", &frame_time) != 1) frame_time = 1.0f / 60.0f;
            std::fclose(ft);
        }
    }
    if (argc > 20) {                                          // explicit camera: eye xyz, target xyz
        cam.eye = make_float3(atof(argv[15]), atof(argv[16]), atof(argv[17]));
        target  = make_float3(atof(argv[18]), atof(argv[19]), atof(argv[20]));
    }
    const float cam_dist = sqrtf(dot(target - cam.eye, target - cam.eye));
    cam.fwd   = normalize(target - cam.eye);
    cam.right = normalize(cross(cam.fwd, make_float3(0, 1, 0)));
    cam.up    = cross(cam.right, cam.fwd);
    cam.focal = (cam.H * 0.5f) / tanf(0.5f * 30.0f * 3.14159265f / 180.0f);

    Light sun;
    sun.dir    = normalize(make_float3(0.55f, 0.75f, 0.45f));
    sun.right  = normalize(cross(make_float3(0, 1, 0), sun.dir));
    sun.up     = cross(sun.dir, sun.right);
    sun.center = make_float3(0.5f * look.box_x, 0.5f, 0.5f * look.box_z);
    sun.half   = 0.9f * fmaxf(1.0f, 0.62f * fmaxf(look.box_x, look.box_z));
    sun.res    = fmaxf(look.box_x, look.box_z) > 1.5f ? 4096 : 2048;

    const int npix = cam.W * cam.H, nshadow = sun.res * sun.res;
    float *depth_a, *depth_b, *sdepth;
    unsigned char* d_rgb;
    cudaMalloc(&depth_a, npix * sizeof(float));
    cudaMalloc(&depth_b, npix * sizeof(float));
    float* depth_p; cudaMalloc(&depth_p, npix * sizeof(float));     // powder grains: never smoothed
    cudaMalloc(&sdepth, nshadow * sizeof(float));
    cudaMalloc(&d_rgb, (size_t)3 * outW * outH);
    std::vector<unsigned char> rgb((size_t)3 * outW * outH);

    float3* d_pos = nullptr;
    float*  d_rs = nullptr;  int* d_nb = nullptr;  int* d_cells = nullptr;
    float   nb_ref = 1.0f;
    DGrid   dg;
    dg.cell = fmaxf(3.0f * look.radius, 1.0f / 160.0f);
    dg.nx = (int)(look.box_x / dg.cell) + 1; dg.ny = (int)(1.0f / dg.cell) + 1; dg.nz = (int)(look.box_z / dg.cell) + 1;
    int capacity = 0, frame = 0;
    int*   d_ids;   cudaMalloc(&d_ids, npix * sizeof(int));
    float* d_glint; cudaMalloc(&d_glint, (size_t)outW * outH * sizeof(float));
    std::vector<float3> pos;
    const int B = 256;
    const dim3 blk2(16, 16);

    for (;; ++frame) {
        char name[64];
        std::snprintf(name, sizeof(name), "/frame_%04d.bin", frame);
        FILE* f = std::fopen((in_dir + name).c_str(), "rb");
        if (!f) break;
        int count = 0;
        if (std::fread(&count, sizeof(int), 1, f) != 1 || count <= 0) { std::fclose(f); break; }
        pos.resize(count);
        size_t got = std::fread(pos.data(), sizeof(float3), count, f);
        std::fclose(f);
        if (got != (size_t)count) { std::printf("frame %d is truncated, stopping\n", frame); break; }
        if (scene.moving())                 // moving obstacles: where they are at the end of this frame
            for (int i = 0; i < look.nobs; ++i) look.obs[i] = obstacle_at(scene.obstacles[i], scene.motions[i], (frame + 1) * frame_time);

        if (count > capacity) {
            cudaFree(d_pos); cudaFree(d_rs); cudaFree(d_nb);
            cudaMalloc(&d_pos, count * sizeof(float3));
            cudaMalloc(&d_rs, count * sizeof(float));
            cudaMalloc(&d_nb, count * sizeof(int));
            capacity = count;
        }
        cudaMemcpy(d_pos, pos.data(), count * sizeof(float3), cudaMemcpyHostToDevice);

        // neighbour counts -> per-particle radius scale
        if (!d_cells) cudaMalloc(&d_cells, (size_t)dg.nx * dg.ny * dg.nz * sizeof(int));
        cudaMemset(d_cells, 0, (size_t)dg.nx * dg.ny * dg.nz * sizeof(int));
        dcount_kernel<<<(count + B - 1) / B, B>>>(d_pos, count, dg, d_cells);
        dgather_kernel<<<(count + B - 1) / B, B>>>(d_pos, count, dg, d_cells, d_nb);
        if (frame == 0) {                      // "packed" reference: the undisturbed starting shape
            std::vector<int> nb(count);
            cudaMemcpy(nb.data(), d_nb, count * sizeof(int), cudaMemcpyDeviceToHost);
            std::nth_element(nb.begin(), nb.begin() + count / 2, nb.end());
            nb_ref = (float)std::max(nb[count / 2], 1);
        }
        dscale_kernel<<<(count + B - 1) / B, B>>>(d_nb, count, nb_ref, grain, powder, keep, lone, d_rs);

        fill_kernel<<<(npix + B - 1) / B, B>>>(depth_a, npix, NO_HIT);
        fill_kernel<<<(nshadow + B - 1) / B, B>>>(sdepth, nshadow, NO_HIT);
        const int solid = powder > 0.0f ? 1 : 0;                        // which particles go into the smoothed surface
        splat_camera_kernel<<<(count + B - 1) / B, B>>>(d_pos, d_rs, count, cam, look.radius, look.lump, depth_a, solid);
        if (powder > 0.0f) {
            fill_kernel<<<(npix + B - 1) / B, B>>>(depth_p, npix, NO_HIT);
            splat_camera_kernel<<<(count + B - 1) / B, B>>>(d_pos, d_rs, count, cam, look.radius, look.lump, depth_p, 2);
        }
        splat_shadow_kernel<<<(count + B - 1) / B, B>>>(d_pos, d_rs, count, sun, look.radius, sdepth);

        cudaMemset(d_ids, 0xFF, npix * sizeof(int));                    // -1: no particle
        splat_id_kernel<<<(count + B - 1) / B, B>>>(d_pos, d_rs, count, cam, look.radius, look.lump, depth_a, d_ids, solid);

        dim3 grid_in((cam.W + 15) / 16, (cam.H + 15) / 16);
        // Blur about one particle width, so separate spheres merge into a surface.
        const float rp = cam.focal * look.radius / cam_dist;             // particle radius in pixels at mid-scene
        const int   sr = look.smooth_r > 0 ? look.smooth_r : min(max((int)(1.2f * rp + 0.5f), 4), 28);
        const float sz = look.smooth_z > 0 ? look.smooth_z : 1.5f * look.radius;
        for (int pass = 0; pass < look.smooth_n; ++pass) {
            smooth_kernel<<<grid_in, blk2>>>(depth_a, depth_b, cam.W, cam.H, sr, sz, 1, 0);
            smooth_kernel<<<grid_in, blk2>>>(depth_b, depth_a, cam.W, cam.H, sr, sz, 0, 1);
        }

        if (powder > 0.0f) {       // lay the powder over the smoothed clumps, and note which pixels it won
            min_kernel<<<(npix + B - 1) / B, B>>>(depth_a, depth_p, npix);
            splat_id_kernel<<<(count + B - 1) / B, B>>>(d_pos, d_rs, count, cam, look.radius, look.lump, depth_a, d_ids, 2);
        }

        dim3 grid_out((outW + 15) / 16, (outH + 15) / 16);
        shade_kernel<<<grid_out, blk2>>>(depth_a, sdepth, d_ids, d_pos, d_rs, cam, sun, look, ss, outW, outH, d_rgb, d_glint);
        sparkle_kernel<<<grid_out, blk2>>>(d_glint, outW, outH, d_rgb);
        cudaMemcpy(rgb.data(), d_rgb, rgb.size(), cudaMemcpyDeviceToHost);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

        std::snprintf(name, sizeof(name), "/frame_%04d.png", frame);
        if (!write_png(out_dir + name, rgb.data(), outW, outH)) {
            std::printf("could not write %s%s\n", out_dir.c_str(), name);
            return 1;
        }
        if (frame % 20 == 0) std::printf("rendered frame %d\n", frame);
    }

    std::printf("%d frames written to %s/\n", frame, out_dir.c_str());
    cudaFree(d_pos); cudaFree(depth_a); cudaFree(depth_b); cudaFree(sdepth); cudaFree(d_rgb);
    return frame > 0 ? 0 : 1;
}
