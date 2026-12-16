#include "solver.h"
#include <cmath>
#include <vector>

template <typename T>
static void dev_alloc(T*& ptr, size_t n) {
    cudaMalloc(&ptr, n * sizeof(T));
    cudaMemset(ptr, 0, n * sizeof(T));
}

void allocate(Particles& p, int count) {
    p.count = count;
    dev_alloc(p.pos, count);
    dev_alloc(p.vel, count);
    dev_alloc(p.mass, count);
    dev_alloc(p.volume, count);
    dev_alloc(p.F_e, 9 * (size_t)count);
    dev_alloc(p.F_p, 9 * (size_t)count);
    dev_alloc(p.alpha, count);
    dev_alloc(p.C, 9 * (size_t)count);
    dev_alloc(p.strength, count);
    dev_alloc(p.stiff, count);
    dev_alloc(p.dens, count);
    dev_alloc(p.field, count);
}

void allocate(Grid& g, const SimParams& sp) {
    g.num_nodes = sp.res_x * sp.grid_res * sp.res_z;
    g.fields    = sp.fields;
    const size_t n = (size_t)g.num_nodes * g.fields;
    dev_alloc(g.mass, n);
    dev_alloc(g.vel, n);
    dev_alloc(g.vel_new, n);
    dev_alloc(g.force, n);
    dev_alloc(g.mpos, n);
}

void release(Particles& p) {
    cudaFree(p.pos); cudaFree(p.vel); cudaFree(p.mass);
    cudaFree(p.volume); cudaFree(p.F_e); cudaFree(p.F_p); cudaFree(p.alpha); cudaFree(p.C); cudaFree(p.strength); cudaFree(p.stiff); cudaFree(p.dens); cudaFree(p.field);
    p = Particles{};
}

void release(Grid& g) {
    cudaFree(g.mass); cudaFree(g.vel); cudaFree(g.vel_new); cudaFree(g.force); cudaFree(g.mpos);
    g = Grid{};
}

__device__ inline float lattice_rand(int x, int y, int z) {
    unsigned h = (unsigned)x * 73856093u ^ (unsigned)y * 19349663u ^ (unsigned)z * 83492791u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; h *= 0x27d4eb2du; h ^= h >> 13;
    return (h & 0xffffffu) / 8388607.5f - 1.0f;          // [-1, 1]
}

// Strength varies in chunks: the starting shape is divided into irregular
// cells about noise_scale across (a Voronoi pattern). Snow inside a cell is
// strong, by a different amount per cell; the thin seams between cells are
// weak. On impact the seams tear first and the cells survive as clumps.
// Runs once after the positions are uploaded.
__global__ void strength_kernel(Particles p, SimParams sp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    float s = 1.0f;
    if (sp.noise > 0.0f) {
        float3 q = p.pos[i];
        const float so = 37.17f * sp.seed;             // seed: a different part of the same pattern
        float fx = q.x / sp.noise_scale + so, fy = q.y / sp.noise_scale + 0.61f * so, fz = q.z / sp.noise_scale + 0.29f * so;
        int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
        float d1 = 1e9f, d2 = 1e9f, cell_rand = 0.0f;
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = ix + dx, cy = iy + dy, cz = iz + dz;
            float px = cx + 0.5f + 0.45f * lattice_rand(cx, cy, cz);
            float py = cy + 0.5f + 0.45f * lattice_rand(cx + 57, cy + 113, cz + 7);
            float pz = cz + 0.5f + 0.45f * lattice_rand(cx + 191, cy + 31, cz + 73);
            float d = sqrtf((fx - px) * (fx - px) + (fy - py) * (fy - py) + (fz - pz) * (fz - pz));
            if (d < d1) { d2 = d1; d1 = d; cell_rand = lattice_rand(cx + 11, cy + 5, cz + 23); }
            else if (d < d2) d2 = d;
        }
        const bool seam = (d2 - d1) < sp.noise_seam;
        // cell_rand in [-1, 1]: a few cells are no stronger than nominal, most are stronger
        s = seam ? fmaxf(1.0f - sp.noise, 0.05f) : 1.0f + sp.noise * (0.6f + 0.6f * cell_rand);
    }
    p.strength[i] = s;
    p.dens[i]     = 1.0f;

    float k = 1.0f;
    if (sp.stiff_noise > 0.0f) {                       // smooth value noise, two octaves
        float n = 0.0f, amp = 1.0f, tot = 0.0f, sc = sp.stiff_scale;
        for (int o = 0; o < 2; ++o) {
            float fx = p.pos[i].x / sc + 17.3f * o + 37.17f * sp.seed, fy = p.pos[i].y / sc + 5.1f * o, fz = p.pos[i].z / sc + 9.7f * o;
            int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
            float tx = fx - ix, ty = fy - iy, tz = fz - iz;
            tx = tx * tx * (3.0f - 2.0f * tx); ty = ty * ty * (3.0f - 2.0f * ty); tz = tz * tz * (3.0f - 2.0f * tz);
            float v = 0.0f;
            for (int c = 0; c < 8; ++c) {
                int ox = c & 1, oy = (c >> 1) & 1, oz = (c >> 2) & 1;
                float w = (ox ? tx : 1.0f - tx) * (oy ? ty : 1.0f - ty) * (oz ? tz : 1.0f - tz);
                v += w * lattice_rand(ix + ox + 301, iy + oy + 77, iz + oz + 19);
            }
            n += amp * v; tot += amp; amp *= 0.5f; sc *= 0.5f;
        }
        k = expf(sp.stiff_noise * fminf(fmaxf(1.6f * n / tot, -1.0f), 1.0f));
    }
    if (sp.shell > 0.0f && sp.scene == 0) {
        float dx = p.pos[i].x - sp.ball_x, dy = p.pos[i].y - sp.ball_y, dz = p.pos[i].z - 0.5f * sp.box_z;
        float t = fminf(fmaxf((sqrtf(dx * dx + dy * dy + dz * dz) / sp.ball_radius - 0.67f) / 0.33f, 0.0f), 1.0f);
        k *= 1.0f + sp.shell * t * t * (3.0f - 2.0f * t);
    }
    p.stiff[i] = k;
}

// Sets everything except position: velocity, mass, volume, F_e = F_p = identity.
__global__ void init_particles_kernel(Particles p, SimParams sp, float spacing, float3 vel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;

    p.vel[i]    = vel;
    p.volume[i] = spacing * spacing * spacing;
    p.mass[i]   = sp.density * p.volume[i];
    p.alpha[i]  = sp.model == 1 ? sp.cc_alpha0 : 0.0f;
    for (int k = 0; k < 9; ++k) {
        float id = (k % 4 == 0) ? 1.0f : 0.0f;
        p.F_e[9 * i + k] = id;
        p.F_p[9 * i + k] = id;
    }
}

// Scene: snow bodies (balls and blocks), each with its own starting velocity.
// The particle count depends on the shapes, so the lattice positions are
// generated once on the host and uploaded; this is setup, not simulation.
// All bodies share one lattice spacing, chosen so the total comes to about
// sp.particles. Snow that would start inside an obstacle is left out.
void init_scene(Particles& p, const SimParams& sp, const std::vector<Body>& bodies) {
    float total = 0.0f;
    for (const Body& b : bodies)
        total += b.type == 1 ? b.w * b.h * b.d : 4.0f / 3.0f * 3.14159265f * b.r * b.r * b.r;
    // Fixed particles per cell if ppc is set; otherwise the total comes to about sp.particles.
    const float spacing = sp.ppc > 0.0f ? sp.dx / cbrtf(sp.ppc) : cbrtf(total / sp.particles);

    // Each particle is nudged off the lattice by up to half a spacing. A perfect
    // lattice breaks along its own rows, which shows up as a regular pattern.
    unsigned rng = 12345u + 7919u * (unsigned)sp.seed;
    auto jitter = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((rng >> 8) / 16777216.0f - 0.5f) * spacing;
    };

    std::vector<float3> pos, vel;
    std::vector<int> fld;
    int body_index = 0;
    auto add = [&](float x, float y, float z, const Body& b) {
        float nx, ny, nz;
        if (sp.num_obstacles > 0 && scene_sdf(sp.obstacles, sp.num_obstacles, x, y, z, &nx, &ny, &nz) < 0.0f) return;
        pos.push_back(make_float3(x, y, z));
        vel.push_back(make_float3(b.vx, b.vy, b.vz));
        fld.push_back(body_index % sp.body_fields);
    };
    for (const Body& b : bodies) {
        if (b.type == 1) {
            const float half[3] = {0.5f * b.w, 0.5f * b.h, 0.5f * b.d};
            const float tilt = b.tilt * 3.14159265f / 180.0f, ct = cosf(tilt), st = sinf(tilt);
            const float yaw = b.yaw * 3.14159265f / 180.0f, cy = cosf(yaw), sy = sinf(yaw);   // then turned about y
            const int nx = (int)ceilf(half[0] / spacing), ny = (int)ceilf(half[1] / spacing),
                      nz = (int)ceilf(half[2] / spacing);
            for (int k = -nz; k <= nz; ++k)
            for (int j = -ny; j <= ny; ++j)
            for (int i = -nx; i <= nx; ++i) {
                float x = i * spacing + jitter(), y = j * spacing + jitter(), z = k * spacing + jitter();
                if (fabsf(x) <= half[0] && fabsf(y) <= half[1] && fabsf(z) <= half[2]) {
                    const float X = ct * x - st * y, Y = st * x + ct * y, Z = z;
                    add(b.x + cy * X + sy * Z, b.y + Y, b.z - sy * X + cy * Z, b);
                }
            }
        } else {
            int n = (int)ceilf(b.r / spacing);
            for (int k = -n; k <= n; ++k)
            for (int j = -n; j <= n; ++j)
            for (int i = -n; i <= n; ++i) {
                float x = i * spacing + jitter(), y = j * spacing + jitter(), z = k * spacing + jitter();
                if (x * x + y * y + z * z <= b.r * b.r) add(b.x + x, b.y + y, b.z + z, b);
            }
        }
        ++body_index;
    }

    allocate(p, (int)pos.size());
    cudaMemcpy(p.pos, pos.data(), pos.size() * sizeof(float3), cudaMemcpyHostToDevice);

    const int B = 256;
    init_particles_kernel<<<(p.count + B - 1) / B, B>>>(p, sp, spacing, make_float3(0.0f, 0.0f, 0.0f));
    cudaMemcpy(p.vel, vel.data(), vel.size() * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(p.field, fld.data(), fld.size() * sizeof(int), cudaMemcpyHostToDevice);
    strength_kernel<<<(p.count + B - 1) / B, B>>>(p, sp);
}

// The single-body scene set by the ball_* / block_* / throw_* options.
void init_scene(Particles& p, const SimParams& sp) {
    Body b;
    b.type = sp.scene == 1 ? 1 : 0;
    b.x = sp.ball_x; b.y = sp.ball_y; b.z = 0.5f * sp.box_z;
    b.r = sp.ball_radius; b.w = sp.block_w; b.h = sp.block_h; b.d = sp.block_d; b.tilt = sp.block_tilt;
    b.vx = sp.throw_vx; b.vy = sp.throw_vy;
    init_scene(p, sp, std::vector<Body>{b});
}
