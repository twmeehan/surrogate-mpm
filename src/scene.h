// Scene files: several snow bodies and solid obstacles.
//
// Shared by the simulator (scene_file=PATH) and the tuning renderer, which
// reads the same file to draw the obstacles. One item per line, # starts a
// comment, sizes are full sizes, angles in degrees:
//
//   ball    x y z  radius              vx vy vz      snow ball
//   block   x y z  w h d  tilt         vx vy vz [yaw] snow block, tilted about z, then turned yaw degrees about y
//   sphere  x y z  radius                            solid sphere
//   box     x y z  w h d  tilt                       solid box, tilted about z (a ramp)
//   post    x z    radius height                     solid vertical cylinder standing on the floor
//   move    t0 t1  vx vy vz                          the obstacle on the line above moves at
//                                                    (vx, vy, vz) m/s from time t0 to t1 (s);
//                                                    up to 4 move lines per obstacle, one after
//                                                    another, give a path of straight pieces
//
// Snow that starts inside an obstacle is left out. A moving obstacle follows
// its path whatever the snow does (the snow does not push it back).
#pragma once
#include <cuda_runtime.h>
#include <cmath>

#define MAX_OBSTACLES 8

struct Obstacle {
    int   type = 0;                 // 0 sphere, 1 box, 2 post
    float cx = 0, cy = 0, cz = 0;   // centre (post: base centre, cy unused)
    float a = 0, b = 0, c = 0;      // sphere: radius; box: half sizes; post: radius, height
    float ct = 1, st = 0;           // box tilt about z: cos, sin
    float vx = 0, vy = 0, vz = 0;   // velocity now (moving obstacles)
};

#define MAX_MOVES 4
// The path of a moving obstacle: straight pieces at constant velocity.
struct Motion {
    int   n = 0;
    float t0[MAX_MOVES] = {0}, t1[MAX_MOVES] = {0};
    float v[MAX_MOVES][3] = {{0}};
};

// The obstacle at time t: moved along its path, with its velocity then.
__host__ __device__ inline Obstacle obstacle_at(const Obstacle& base, const Motion& m, float t) {
    Obstacle o = base;
    o.vx = o.vy = o.vz = 0.0f;
    for (int k = 0; k < m.n; ++k) {
        const float s = fminf(fmaxf(t - m.t0[k], 0.0f), m.t1[k] - m.t0[k]);
        o.cx += m.v[k][0] * s; o.cy += m.v[k][1] * s; o.cz += m.v[k][2] * s;
        if (t >= m.t0[k] && t < m.t1[k]) { o.vx = m.v[k][0]; o.vy = m.v[k][1]; o.vz = m.v[k][2]; }
    }
    return o;
}

// Signed distance from (x, y, z) to one obstacle (negative inside) and the
// outward surface direction there.
__host__ __device__ inline float obstacle_sdf(const Obstacle& o, float x, float y, float z, float* nx, float* ny, float* nz) {
    const float dx = x - o.cx, dy = y - o.cy, dz = z - o.cz;
    if (o.type == 0) {
        const float r = sqrtf(dx * dx + dy * dy + dz * dz);
        const float s = r > 1e-12f ? 1.0f / r : 0.0f;
        *nx = dx * s; *ny = r > 1e-12f ? dy * s : 1.0f; *nz = dz * s;
        return r - o.a;
    }
    if (o.type == 1) {
        const float p[3] = {o.ct * dx + o.st * dy, -o.st * dx + o.ct * dy, dz};   // box frame
        const float h[3] = {o.a, o.b, o.c};
        float q[3], out = 0.0f, inside = -1e30f, n[3] = {0, 0, 0};
        int   ax = 0;
        for (int k = 0; k < 3; ++k) {
            q[k] = fabsf(p[k]) - h[k];
            if (q[k] > 0.0f) out += q[k] * q[k];
            if (q[k] > inside) { inside = q[k]; ax = k; }
        }
        float d;
        if (out > 0.0f) {
            d = sqrtf(out);
            for (int k = 0; k < 3; ++k) n[k] = q[k] > 0.0f ? copysignf(q[k], p[k]) / d : 0.0f;
        } else {
            d = inside;
            n[ax] = p[ax] >= 0.0f ? 1.0f : -1.0f;
        }
        *nx = o.ct * n[0] - o.st * n[1]; *ny = o.st * n[0] + o.ct * n[1]; *nz = n[2];
        return d;
    }
    // post: cylinder along y, from below the floor up to height b
    const float rr = sqrtf(dx * dx + dz * dz);
    const float qr = rr - o.a, qy = y - o.b;
    float d, n[2] = {0, 0};
    if (qr > 0.0f || qy > 0.0f) {
        const float ar = fmaxf(qr, 0.0f), ay = fmaxf(qy, 0.0f);
        d = sqrtf(ar * ar + ay * ay);
        n[0] = ar / d; n[1] = ay / d;
    } else if (qr > qy) { d = qr; n[0] = 1.0f; }
    else                { d = qy; n[1] = 1.0f; }
    const float s = rr > 1e-12f ? 1.0f / rr : 0.0f;
    *nx = n[0] * dx * s; *ny = n[1]; *nz = n[0] * dz * s;
    return d;
}

// Nearest obstacle: its signed distance and surface direction (1e30 if none),
// and optionally which obstacle it is.
__host__ __device__ inline float scene_sdf(const Obstacle* obs, int count, float x, float y, float z,
                                           float* nx, float* ny, float* nz, int* which = nullptr) {
    float best = 1e30f;
    *nx = 0.0f; *ny = 1.0f; *nz = 0.0f;
    if (which) *which = 0;
    for (int i = 0; i < count; ++i) {
        float a, b, c;
        const float d = obstacle_sdf(obs[i], x, y, z, &a, &b, &c);
        if (d < best) { best = d; *nx = a; *ny = b; *nz = c; if (which) *which = i; }
    }
    return best;
}

#ifndef __CUDACC_RTC__
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct Body {
    int   type = 0;                 // 0 ball, 1 block
    float x = 0, y = 0, z = 0;
    float r = 0, w = 0, h = 0, d = 0, tilt = 0, yaw = 0;
    float vx = 0, vy = 0, vz = 0;
};

struct SceneSpec {
    std::vector<Body>     bodies;
    std::vector<Obstacle> obstacles;
    std::vector<Motion>   motions;      // one per obstacle (n = 0: it stays put)
    bool moving() const { for (const Motion& m : motions) if (m.n > 0) return true; return false; }
};

// Reads a scene file. Returns false, with a message, on any malformed line.
inline bool read_scene(const std::string& path, SceneSpec& s, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) { err = "cannot open " + path; return false; }
    char line[512];
    int  lineno = 0;
    while (std::fgets(line, sizeof(line), f)) {
        ++lineno;
        if (char* h = std::strchr(line, '#')) *h = 0;
        char  kind[32] = {0};
        float v[11] = {0};
        const int n = std::sscanf(line, "%31s %f %f %f %f %f %f %f %f %f %f %f", kind,
                                  &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10]);
        if (n <= 0) continue;
        const std::string k(kind);
        const float deg = 3.14159265f / 180.0f;
        auto bad = [&](const char* what) {
            err = path + ":" + std::to_string(lineno) + ": " + what;
            std::fclose(f);
            return false;
        };
        if (k == "ball") {
            if (n != 8) return bad("ball needs: x y z radius vx vy vz");
            Body b; b.type = 0; b.x = v[0]; b.y = v[1]; b.z = v[2]; b.r = v[3];
            b.vx = v[4]; b.vy = v[5]; b.vz = v[6];
            s.bodies.push_back(b);
        } else if (k == "block") {
            if (n != 11 && n != 12) return bad("block needs: x y z w h d tilt vx vy vz [yaw]");
            Body b; b.type = 1; b.x = v[0]; b.y = v[1]; b.z = v[2]; b.w = v[3]; b.h = v[4]; b.d = v[5];
            b.tilt = v[6]; b.vx = v[7]; b.vy = v[8]; b.vz = v[9]; b.yaw = n == 12 ? v[10] : 0.0f;
            s.bodies.push_back(b);
        } else if (k == "sphere" || k == "box" || k == "post") {
            if ((int)s.obstacles.size() >= MAX_OBSTACLES) return bad("too many obstacles");
            Obstacle o;
            if (k == "sphere") {
                if (n != 5) return bad("sphere needs: x y z radius");
                o.type = 0; o.cx = v[0]; o.cy = v[1]; o.cz = v[2]; o.a = v[3];
            } else if (k == "box") {
                if (n != 8) return bad("box needs: x y z w h d tilt");
                o.type = 1; o.cx = v[0]; o.cy = v[1]; o.cz = v[2];
                o.a = 0.5f * v[3]; o.b = 0.5f * v[4]; o.c = 0.5f * v[5];
                o.ct = std::cos(v[6] * deg); o.st = std::sin(v[6] * deg);
            } else {
                if (n != 5) return bad("post needs: x z radius height");
                o.type = 2; o.cx = v[0]; o.cz = v[1]; o.a = v[2]; o.b = v[3];
            }
            s.obstacles.push_back(o);
            s.motions.push_back(Motion());
        } else if (k == "move") {
            if (n != 6) return bad("move needs: t0 t1 vx vy vz");
            if (s.obstacles.empty()) return bad("move must follow an obstacle line");
            Motion& m = s.motions.back();
            if (m.n >= MAX_MOVES) return bad("too many move lines for one obstacle");
            if (v[1] < v[0]) return bad("move needs t1 >= t0");
            m.t0[m.n] = v[0]; m.t1[m.n] = v[1];
            m.v[m.n][0] = v[2]; m.v[m.n][1] = v[3]; m.v[m.n][2] = v[4];
            ++m.n;
        } else {
            return bad(("unknown item '" + k + "'").c_str());
        }
    }
    std::fclose(f);
    return true;
}
#endif
