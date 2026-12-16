// Measure jiggle in a run:  motion FRAMES_DIR [fps]
// Per-particle displacement between frames gives velocity. Reports
//   speed : RMS particle speed (m/s) over time
//   jiggle: share of motion that reverses direction from one frame to the next
//           (0 = smooth motion or at rest, higher = vibrating back and forth)
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
static bool load(const std::string& d, int f, std::vector<float>& p) {
    char name[64]; std::snprintf(name, sizeof(name), "/frame_%04d.bin", f);
    FILE* fh = std::fopen((d + name).c_str(), "rb"); if (!fh) return false;
    int n = 0; if (std::fread(&n, 4, 1, fh) != 1 || n <= 0) { std::fclose(fh); return false; }
    p.resize(3 * (size_t)n); size_t got = std::fread(p.data(), 4, p.size(), fh); std::fclose(fh);
    return got == p.size();
}
int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string d = argv[1]; double fps = argc > 2 ? std::atof(argv[2]) : 60.0;
    std::vector<float> prev, cur, pv, v; std::vector<double> speed, jig;
    if (!load(d, 0, prev)) { std::printf("no frames\n"); return 1; }
    for (int f = 1; load(d, f, cur) && cur.size() == prev.size(); ++f) {
        size_t n = cur.size() / 3; v.resize(cur.size());
        double s2 = 0, neg = 0, mag = 0;
        for (size_t i = 0; i < n; ++i) {
            double a[3], sq = 0;
            for (int k = 0; k < 3; ++k) { a[k] = (cur[3*i+k] - prev[3*i+k]) * fps; v[3*i+k] = (float)a[k]; sq += a[k]*a[k]; }
            s2 += sq;
            if (!pv.empty()) {
                double dot = a[0]*pv[3*i] + a[1]*pv[3*i+1] + a[2]*pv[3*i+2];
                double pm = std::sqrt((double)pv[3*i]*pv[3*i] + (double)pv[3*i+1]*pv[3*i+1] + (double)pv[3*i+2]*pv[3*i+2]);
                if (dot < 0) neg -= dot; mag += std::sqrt(sq) * pm;
            }
        }
        speed.push_back(std::sqrt(s2 / n));
        if (!pv.empty()) jig.push_back(mag > 0 ? neg / mag : 0);
        pv = v; prev.swap(cur);
    }
    if (argc > 3) for (size_t i = 0; i < jig.size(); ++i) std::printf("%zu:%.2f/%.2f ", i + 1, speed[i + 1], jig[i]);
    if (argc > 3) std::printf("\n");
    int n = (int)speed.size(); if (n < 4) { std::printf("too few frames\n"); return 1; }
    std::printf("speed ");
    for (int i = 0; i < n; i += (n / 16 > 0 ? n / 16 : 1)) std::printf(" %.2f", speed[i]);
    double ls = 0, lj = 0, pj = 0; int c = 0;
    for (int i = n / 2; i < n; ++i) { ls += speed[i]; ++c; }
    int cj = 0; for (int i = n / 2 - 1; i < (int)jig.size(); ++i) { lj += jig[i]; ++cj; }
    for (double j : jig) if (j > pj) pj = j;
    std::printf("\nlate-half speed %.3f m/s | late-half jiggle %.3f | peak jiggle %.3f\n", ls / c, lj / cj, pj);
}
