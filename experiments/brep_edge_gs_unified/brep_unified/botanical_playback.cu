// Forward-only CUDA kernels. All pointers are owned by contiguous Torch tensors.
#include <cmath>
#include <cstring>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#define D __device__ __forceinline__
#define ROW                                                                                        \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                                 \
    if (i >= n)                                                                                    \
    return
using V = float3;
struct M {
    V a, b, c;
}; // rows
D V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
D float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
D float norm(V a) { return sqrtf(dot(a, a)); }
D V unit(V a) { return a * rsqrtf(fmaxf(dot(a, a), 1e-35f)); }
D M eye() { return {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; }
D M trans(M m) { return {{m.a.x, m.b.x, m.c.x}, {m.a.y, m.b.y, m.c.y}, {m.a.z, m.b.z, m.c.z}}; }
D M operator+(M x, M y) { return {x.a + y.a, x.b + y.b, x.c + y.c}; }
D M operator*(M x, float s) { return {x.a * s, x.b * s, x.c * s}; }
D V operator*(M m, V x) { return {dot(m.a, x), dot(m.b, x), dot(m.c, x)}; }
D M operator*(M x, M y) {
    M t = trans(y);
    return {t * x.a, t * x.b, t * x.c};
}
D M outer(V x, V y) { return {y * x.x, y * x.y, y * x.z}; }
D M dual(M m) {
    V a = cross(m.b, m.c);
    return M{a, cross(m.c, m.a), cross(m.a, m.b)} * (1 / dot(a, m.a));
}
D M rot(V v) {
    float a = norm(v);
    float s = a < 1e-5f ? 1 : sinf(a) / a;
    float h = a < 1e-3f ? .5f : (1 - cosf(a)) / (a * a);
    M k = {{0, -v.z, v.y}, {v.z, 0, -v.x}, {-v.y, v.x, 0}};
    return eye() + k * s + (k * k) * h;
}
D V logrot(M r) {
    V v = V{r.c.y - r.b.z, r.a.z - r.c.x, r.b.x - r.a.y} * .5f;
    float t = norm(v);
    return v * (t < 1e-6f ? 1 : atan2f(t, .5f * (r.a.x + r.b.y + r.c.z - 1)) / t);
}
D M polar(M j) {
#pragma unroll
    for (int k = 0; k < 5; k++)
        j = (j + dual(j)) * .5f;
    return j;
}
struct Pose {
    V x;
    M j;
};
__global__ void forward_tree(int n, int levels, int *offsets, int *order, int *parent, V *nodes,
                             V *vec, Pose *frames) {
    // One level barrier per topological depth. Empty roots are identity frames.
    for (int d = 0; d < levels; d++) {
        for (int k = offsets[d] + threadIdx.x; k < offsets[d + 1]; k += blockDim.x) {
            int a = order[k], b = parent[a];
            Pose p = {nodes[a], eye()};
            if (a != b) {
                p.j = frames[b].j * rot(vec[a]);
                p.x = frames[b].x + p.j * (nodes[a] - nodes[b]);
            }
            frames[a] = p;
        }
        __syncthreads();
    }
}
__global__ void collars(int n, int2 *query, V *rest, int *parent, V *nodes, V *vec, float *radius,
                        Pose *frames, Pose *out) {
    ROW;
    int k = query[i].x, a = query[i].y;
    Pose p = frames[a];
    p.x = p.x + p.j * (rest[k] - nodes[a]);
    while (parent[a] != a) {
        V pivot = frames[parent[a]].x;
        V z = p.x - pivot;
        float r = radius[a], l = norm(z);
        if (l < 2.5f * r) {
            float t = fmaxf(0, (l / r - 1) / 1.5f);
            V v = frames[a].j * vec[a];
            M R = rot(v * (t * t * (3 - 2 * t) - 1));
            V q = R * z;
            p.x = pivot + q;
            p.j = (R + outer(cross(v, q), unit(z) * (4 * t * (1 - t) / r))) * p.j;
        }
        a = parent[a];
    }
    out[k] = p;
}
struct Spine {
    V delta, side, tangent;
    float u, next;
};
struct Station {
    M frame;
    V spin, center, bent;
};
struct Leaf {
    V normal, e2;
    float len, width, phase, soft;
};
D void eval_spines(int i, int n, int stride, Leaf *leaves, Spine *rods, float4 *modes, float *power,
                   float *phase, Station *stations, M *hinge, float2 *wave, float *material,
                   float *gain) {

    Leaf l = leaves[i];
    float4 v = modes[i];
    float soft = l.soft * gain[i], strength = power[i] * soft;
    float phi = l.phase - 3 * phase[0];
    wave[i] = {.032f * l.width * strength / material[2], phi};
    hinge[i] = rot((l.e2 * v.x + l.normal * v.y) * soft);
    M f = eye();
    V y = {};
    float prev = 0;
    for (int j = i * stride; j < (i + 1) * stride; j++) {
        Spine r = rods[j];
        if (r.next == 0)
            break;
        float a = r.next;
        float flex = soft * v.z * a +
                     .0108f * strength * l.width / l.len * powf(a, 1.6f) * sinf(4 * a + phi);
        M turn = rot(r.side * (flex - prev)) * rot(r.tangent * (soft * v.w * (a - r.u)));
        V spin = f * logrot(turn);
        V bent = rot(spin * .5f) * (f * r.delta);
        stations[j] = {f, spin, y, bent};
        f = f * turn;
        y = y + bent;
        prev = flex;
    }
}
__global__ void spines(int n, int stride, Leaf *leaves, Spine *rods, float4 *modes, float *power,
                       float *phase, Station *stations, M *hinge, float2 *wave, float *material,
                       float *gain) {
    ROW;
    eval_spines(i, n, stride, leaves, rods, modes, power, phase, stations, hinge, wave, material,
                gain);
}
struct Site {
    V offset, ds, grad;
    float s, t, w, dt;
};
D void eval_blade(int i, int n, int2 *ids, Site *sites, Leaf *leaves, Spine *rods,
                  Station *stations, float2 *wave, Pose *local) {

    int h = ids[i].x, k = ids[i].y;
    Site m = sites[i];
    Station st = stations[k];
    M f = rot(st.spin * m.t) * st.frame;
    float a = wave[h].x, s = m.s, b = powf(s, .6f), sn, cs;
    sincosf(4 * s + wave[h].y, &sn, &cs);
    float flutter = a * s * b * sn;
    V normal = leaves[h].normal;
    V offset = f * (m.offset + normal * (flutter * m.w));
    V along = st.bent - f * rods[k].delta + cross(st.spin, offset);
    V grad = m.ds * (a * b * (1.6f * sn + 4 * s * cs) * m.w) + m.grad * flutter;
    local[i] = {st.center + st.bent * m.t + offset,
                f + outer(along * m.dt, m.ds) + outer(f * normal, grad)};
}
__global__ void blade(int n, int2 *ids, Site *sites, Leaf *leaves, Spine *rods, Station *stations,
                      float2 *wave, Pose *local) {
    ROW;
    eval_blade(i, n, ids, sites, leaves, rods, stations, wave, local);
}
struct Weight {
    V grad;
    float blend, distance;
};
D Pose extend(int src, int dst, Pose *p, V *rest) {
    Pose v = p[src];
    v.x = v.x + v.j * (rest[dst] - rest[src]);
    return v;
}
D void eval_anchors(int i, int n, int start, int4 *info, int2 *map, V *rest, Pose *posed,
                    Pose *local, M *hinge, Leaf *leaves, Pose *base) {

    i += start;
    int4 a = info[i];
    Pose v = posed[a.y];
    M f = polar(v.j);
    if (a.z >= 0) {
        Pose p = extend(a.z, map[a.x].x, posed, rest);
        f = polar(p.j);
        if (a.w) {
            V d = p.x - v.x;
            float g = 1 / (6 + norm(d) / (.04f * leaves[i].len));
            M r = polar(v.j);
            f = rot(logrot(f * trans(r)) * g) * r;
            v.x = v.x + d * g;
        } else
            v.x = p.x;
    }
    f = f * hinge[i];
    base[i] = {v.x - f * local[a.x].x, f};
}
__global__ void anchors(int n, int start, int4 *info, int2 *map, V *rest, Pose *posed, Pose *local,
                        M *hinge, Leaf *leaves, Pose *base) {
    ROW;
    eval_anchors(i, n, start, info, map, rest, posed, local, hinge, leaves, base);
}
D void eval_tier(int i, int n, int start, int2 *map, int2 *ids, Weight *weights, V *rest,
                 Pose *posed, Pose *local, Pose *base, float *gain, int check, int size) {

    i += start;
    int h = ids[i].x, d = map[i].x, src = map[i].y;
    Pose b = base[h], v = local[i];
    v = {b.x + b.j * v.x, b.j * v.j};
    if (src >= 0) {
        Pose p = extend(src, d, posed, rest);
        Weight w = weights[i];
        V z = v.x - p.x;
        float l = norm(z);
        float beta = fminf(1 - w.blend, .01f * w.distance / fmaxf(1e-14f, l));
        V grad =
            w.grad * (beta >= 1 - w.blend ? fminf(1, .18f / fmaxf(1e-15f, l * norm(w.grad))) : 0);
        v.x = v.x - z * beta;
        v.j = p.j * beta + v.j * (1 - beta) + outer(z, grad);
    }
    if (check && d < size && dot(v.j.a, cross(v.j.b, v.j.c)) <= .655f)
        atomicExch(gain + h, .8f);
    posed[d] = v;
}
__global__ void tier(int n, int start, int2 *map, int2 *ids, Weight *weights, V *rest, Pose *posed,
                     Pose *local, Pose *base, float *gain, int check, int size) {
    ROW;
    eval_tier(i, n, start, map, ids, weights, rest, posed, local, base, gain, check, size);
}
__global__ void weld(int n, int2 *edges, float *limit, int *ids, Pose *pose, float4 *delta,
                     float sp, int *islands, int *bad, int last) {
    ROW;
    int a = edges[i].x, b = edges[i].y;
    V d = pose[ids[a]].x - pose[ids[b]].x;
    float l = norm(d), ex = l - limit[i];
    if (last) {
        if (ex > .02f * sp)
            atomicExch(bad + islands[a], 1);
        return;
    }
    if (ex <= 1e-5f * sp)
        return;
    d = d * (.5f * ex / l);
    for (int k = 0; k < 2; k++) {
        float4 *t = delta + (k ? a : b);
        atomicAdd(&t->x, d.x);
        atomicAdd(&t->y, d.y);
        atomicAdd(&t->z, d.z);
        atomicAdd(&t->w, 1);
        d = d * (-1);
    }
}
__global__ void correct(int n, int *ids, Pose *pose, float4 *delta, V *rest, int *islands, int *bad,
                        int mode) {
    ROW;
    int k = ids[i], h = islands[i];
    if (mode == 1) {
        if (bad[h]) {
            V d = pose[k].x - rest[k];
            float4 *t = delta + h;
            atomicAdd(&t->x, d.x);
            atomicAdd(&t->y, d.y);
            atomicAdd(&t->z, d.z);
            atomicAdd(&t->w, 1);
        }
        return;
    }
    float4 v = delta[mode ? h : i];
    if (v.w > 0)
        pose[k].x = (mode ? rest[k] : pose[k].x) + V{v.x, v.y, v.z} * (1 / v.w);
    if (!mode)
        delta[i] = {};
}
struct Cov {
    float xx, xy, xz, yy, yz, zz;
};
D Cov pack(M f) {
    return {dot(f.a, f.a), dot(f.a, f.b), dot(f.a, f.c),
            dot(f.b, f.b), dot(f.b, f.c), dot(f.c, f.c)};
}
// Square-root LogDet projection. f <- f (I - (1-b/s) vv^T),
// v = f^T n / s. Avoid subtracting nearly equal variances in thin sheets.
D void cut(M &f, V v, float b) {
    float s = norm(v);
    if (s > b && s > 0) {
        v = v * (1 / s);
        f = f + outer(f * v, v) * (b / s - 1);
    }
}
__global__ void transport(int n, int *parents, V *offset, M *factors, Pose *posed, V *x, M *f,
                          Cov *cov) {
    ROW;
    Pose p = posed[parents[i]];
    x[i] = p.x + p.j * offset[i];
    M a = p.j * factors[i];
    f[i] = a;
    cov[i] = pack(a);
}
struct Chart {
    V u, v, uv;
}; // uv.z = minimum sheet cap
D V closest(V a, V b) {
    V d = b - a;
    return a + d * __saturatef(-dot(a, d) / fmaxf(1e-35f, dot(d, d)));
}
__global__ void seed(int n, int4 *atlas, Chart *chart, V *material, V *rest, V *x, float *opacity) {
    ROW;
    int4 t = atlas[i];
    Chart ch = chart[i];
    V p = ch.uv;
    p.z = 0;
    float best = INFINITY, dist = INFINITY;
    bool in = false;
    for (int k = t.y; k < t.z; k++) {
        V a = material[k] - p, b = material[k + 1] - p;
        if ((a.y > 0) != (b.y > 0) && (a.x + (b.x - a.x) * (-a.y) / (b.y - a.y) > 0))
            in = !in;
        V z = closest(a, b);
        dist = fminf(dist, dot(z, z));
        V q = closest(rest[k] - x[t.x], rest[k + 1] - x[t.x]);
        if (dot(q, q) < best) {
            best = dot(q, q);
            atlas[i].w = k;
        }
    }
    chart[i].uv.z = fmaxf(ch.uv.z, .7f * sqrtf(dist));
    if (!in || dist <= 0)
        opacity[t.x] = 0;
}
__global__ void boundary(int n, int4 *atlas, Chart *chart, V *material, int *rim, int *parents,
                         Pose *posed, V *x, M *factors, Cov *cov) {
    ROW;
    int4 t = atlas[i];
    int id = t.x;
    M inv = dual(posed[parents[id]].j);
    Chart c = chart[i];
    V u = inv * c.u, v = inv * c.v, normal = unit(inv * cross(c.u, c.v)), uv = c.uv;
    uv.z = 0;
    M f = factors[id];
    cut(f, trans(f) * normal, c.uv.z * .9995f);
    // Segment AABBs outside the support cannot be witnesses. Visit the
    // preindexed nearest rest segment first, then every unexcluded segment.
    for (int space = 0; space < 2; space++) {
        M ft = trans(f);
        V g = ft * u, h = ft * v;
        float l = norm(g), m = norm(h);
        V e = unit(g), b = unit(cross(cross(g, h), g));
        M W = space ? trans(dual(f))
                    : M{{1 / l, 0, 0}, {-dot(e, h) / (l * dot(h, b)), 1 / dot(h, b), 0}, {}};
        V center = space ? x[id] : uv;
        V r = (space ? V{norm(f.a), norm(f.b), norm(f.c)} : V{l, m, 0}) * 2.781f;
        for (int j = t.y - 1; j < t.z; j++) {
            if (j == t.w)
                continue;
            int k = j < t.y ? t.w : j;
            V a = (space ? posed[rim[k]].x : material[k]) - center;
            V d = (space ? posed[rim[k + 1]].x : material[k + 1]) - center;
            if (fminf(a.x, d.x) > r.x || fmaxf(a.x, d.x) < -r.x || fminf(a.y, d.y) > r.y ||
                fmaxf(a.y, d.y) < -r.y || fminf(a.z, d.z) > r.z || fmaxf(a.z, d.z) < -r.z)
                continue;
            V z = closest(W * a, W * d);
            float rho = norm(z);
            if (rho < 2.781f) {
                // Supporting plane of the entire segment in whitened coordinates.
                // Earlier cuts only shrink support. Keep W fixed within this pass.
                V w = trans(W) * unit(z);
                cut(f, trans(f) * (space ? w : u * w.x + v * w.y), .3595f * rho);
            }
        }
    }
    factors[id] = f;
    cov[id] = pack(f);
}
__global__ void tube(int n, int2 *sources, int2 *ends, float2 *radii, int *ptr, int *candidates,
                     Pose *nodes, V *centers, M *factors, Cov *cov, float4 *audit) {
    ROW;
    int id = sources[i].x, k = sources[i].y;
    V x = centers[id];
    float best = INFINITY;
    int end = ptr[k + 1], first = ptr[k];
    V normal = {};
    float gap = 0;
    for (int j = first - 1; j < end; j++) {
        int h = j < first ? k : candidates[j];
        V a = nodes[ends[h].x].x, d = nodes[ends[h].y].x - a;
        float t = dot(x - a, d) / dot(d, d);
        bool valid = t >= 0 && t <= 1;
        if (j >= first && !valid)
            continue;
        V radial = (x - a) - d * t;
        float l = norm(radial);
        float2 r = radii[h];
        if (j >= first && (l >= best || l > 2.2f * fmaxf(r.x, r.y)))
            continue;
        normal = unit(radial);
        gap = r.x + __saturatef(t) * (r.y - r.x) - l;
        if (j < first && valid)
            break;
        if (j >= first)
            best = l;
    }
    audit[i] = {normal.x, normal.y, normal.z, gap};
    if (gap > 0) {
        M f = factors[id];
        cut(f, trans(f) * normal, gap * .4175f);
        factors[id] = f;
        cov[id] = pack(f);
    }
}
// Link the installed RaDe-GS forward ABI. Its training wrapper reads back
// the instance count. Here inactive slots sort after all valid tile IDs.
namespace glm {
enum qualifier { packed_highp };
template <int L, class T, qualifier Q> struct vec;
} // namespace glm
using G = glm::vec<3, float, glm::packed_highp>;
namespace FORWARD {
void preprocess(int, int, int, const float *, const G *, float,
                const glm::vec<4, float, glm::packed_highp> *, const float *, const float *, bool *,
                const float *, const float *, const float *, const float *, const G *, int, int,
                float, float, float, float, int *, float2 *, float *, float2 *, float3 *, float *,
                float *, float4 *, dim3, unsigned *, bool);
void render(dim3, dim3, const uint2 *, const unsigned *, int, int, const float2 *, const float *,
            const float *, const float2 *, const float3 *, const float4 *, float, float, float *,
            unsigned *, const float *, float *, float *, float *, float *, float *, float *,
            float *);
} // namespace FORWARD
using Key = unsigned long long;
__global__ void bin(int n, float2 *xy, int *radius, float *z, unsigned *ptr, Key *keys,
                    unsigned *rows, int cols, int lines, unsigned cap, int *overflow) {
    ROW;
    unsigned k = i ? ptr[i - 1] : 0;
    if (ptr[i] > cap) {
        atomicExch(overflow, 1);
        return;
    }
    if (k == ptr[i])
        return;
    float2 p = xy[i];
    int r = radius[i];
    int x0 = max(0, int((p.x - r) / 16)), x1 = min(cols, int((p.x + r + 15) / 16));
    int y0 = max(0, int((p.y - r) / 16)), y1 = min(lines, int((p.y + r + 15) / 16));
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            keys[k] = (Key(y * cols + x) << 32) | __float_as_uint(z[i]);
            rows[k++] = i;
        }
}
__global__ void ranges(int n, Key *keys, uint2 *tiles, int count) {
    ROW;
    unsigned id = keys[i] >> 32;
    if (id >= count)
        return;
    if (!i || id != keys[i - 1] >> 32)
        tiles[id].x = i;
    if (i + 1 == n || id != keys[i + 1] >> 32)
        tiles[id].y = i + 1;
}
struct Pool {
    char *ptr;
    template <class T> T *take(size_t n) {
        T *p = (T *)ptr;
        ptr += (sizeof(T) * n + 255) & ~size_t(255);
        return p;
    }
};
extern "C" int raster(int n, int w, int h, float fx, float fy, float *x, float *cov, float *opacity,
                      float *sh, float *rgb, float *view, float *proj, float *eye, float *bg,
                      float *out, float *alpha, char *workspace, size_t bytes, int cap,
                      int *overflow) {
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    int pixels = w * h, count = grid.x * grid.y;
    Pool a{workspace};
    auto xy = a.take<float2>(n), plane = a.take<float2>(n);
    auto z = a.take<float>(n), color = a.take<float>(3 * n);
    auto normal = a.take<float3>(n);
    auto conic = a.take<float4>(n);
    auto rad = a.take<int>(n);
    auto clamped = a.take<bool>(3 * n);
    auto ptr = a.take<unsigned>(n);
    auto keys = a.take<Key>(cap), sorted = a.take<Key>(cap);
    auto rows = a.take<unsigned>(cap), list = a.take<unsigned>(cap);
    auto tiles = a.take<uint2>(count);
    auto contrib = a.take<unsigned>(2 * pixels);
    auto scratch = a.take<float>(8 * pixels);
    size_t used = a.ptr - workspace;
    if (used >= bytes)
        return -1;
    size_t size = bytes - used;
    FORWARD::preprocess(n, 3, 16, x, nullptr, 1, nullptr, opacity, sh, clamped, cov, rgb, view,
                        proj, (G *)eye, w, h, fx, fy, w / (2 * fx), h / (2 * fy), rad, xy, z, plane,
                        normal, nullptr, color, conic, grid, ptr, false);
    auto err = cub::DeviceScan::InclusiveSum(a.ptr, size, ptr, ptr, n);
    if (err)
        return err;
    cudaMemsetAsync(keys, 255, sizeof(Key) * cap);
    bin<<<(n + 255) / 256, 256>>>(n, xy, rad, z, ptr, keys, rows, grid.x, grid.y, cap, overflow);
    size = bytes - used;
    err = cub::DeviceRadixSort::SortPairs(a.ptr, size, keys, sorted, rows, list, cap, 0,
                                          64 - __builtin_clz(count));
    if (err)
        return err;
    cudaMemsetAsync(tiles, 0, count * sizeof(uint2));
    ranges<<<(cap + 255) / 256, 256>>>(cap, sorted, tiles, count);
    FORWARD::render(grid, dim3(16, 16), tiles, list, w, h, xy, rgb ? rgb : color, z, plane, normal,
                    conic, fx, fy, alpha, contrib, bg, out, scratch, scratch + pixels,
                    scratch + 2 * pixels, scratch + 5 * pixels, scratch + 6 * pixels,
                    scratch + 7 * pixels);
    return cudaGetLastError();
}

// Only a failed leaf pays for the determinant backtracking. Its entire
// collar and rod are solved again before the next tier observes it.
__global__ void retry(int n, int start, int stride, Leaf *leaves, Spine *rods, float4 *modes,
                      float *power, float *phase, Station *stations, M *hinge, float2 *wave,
                      float *material, float *gain, int2 *ids, Site *sites, Pose *local, int4 *info,
                      int2 *map, V *rest, Pose *posed, Pose *base, Weight *weights, int size,
                      int *cuts) {
    int h = start + blockIdx.x;
    __shared__ int failed;
    if (gain[h] == 1)
        return;
    int lo = cuts[h], hi = cuts[h + 1];
    float scale = .8f;
    for (int j = 0; j < 12; j++) {
        if (!threadIdx.x) {
            failed = 0;
            gain[h] = scale;
            eval_spines(h, n, stride, leaves, rods, modes, power, phase, stations, hinge, wave,
                        material, gain);
        }
        __syncthreads();
        for (int k = lo + threadIdx.x; k < hi; k += blockDim.x)
            eval_blade(k, n, ids, sites, leaves, rods, stations, wave, local);
        __syncthreads();
        if (!threadIdx.x)
            eval_anchors(h, n, 0, info, map, rest, posed, local, hinge, leaves, base);
        __syncthreads();
        for (int k = lo + threadIdx.x; k < hi; k += blockDim.x) {
            eval_tier(k, n, 0, map, ids, weights, rest, posed, local, base, gain, 0, size);
            int d = map[k].x;
            M m = posed[d].j;
            if (d < size && dot(m.a, cross(m.b, m.c)) <= .655f)
                atomicExch(&failed, 1);
        }
        __syncthreads();
        if (!failed)
            break;
        scale *= .8f;
    }
}
extern "C" int launch(const char *name, int n, void **args) {
    if (!n)
        return 0;
    if (!strcmp(name, "retry"))
        return cudaLaunchKernel((const void *)retry, dim3(n), dim3(256), args);
#define RUN(fn)                                                                                    \
    if (!strcmp(name, #fn))                                                                        \
        return cudaLaunchKernel((const void *)fn, dim3((n + 127) / 128), dim3(128), args);
    RUN(forward_tree)
    RUN(collars) RUN(spines) RUN(blade) RUN(anchors) RUN(tier) RUN(weld) RUN(correct) RUN(transport)
        RUN(seed) RUN(boundary) RUN(tube) return -1;
}

// Dense short spine and vein tables at setup. No material x segment temporary.
extern "C" void project_segments(int n, int m, const double *x, const double *a, const double *b,
                                 long *index, double *t, double *distance) {
    for (int i = 0; i < n; i++) {
        double best = INFINITY;
        for (int k = 0; k < m; k++) {
            double dx = x[3 * i] - a[3 * k], dy = x[3 * i + 1] - a[3 * k + 1],
                   dz = x[3 * i + 2] - a[3 * k + 2];
            double u = b[3 * k] - a[3 * k], v = b[3 * k + 1] - a[3 * k + 1],
                   w = b[3 * k + 2] - a[3 * k + 2];
            double f =
                fmin(1., fmax(0., (u * dx + v * dy + w * dz) / fmax(1e-20, u * u + v * v + w * w)));
            dx -= f * u;
            dy -= f * v;
            dz -= f * w;
            double d = dx * dx + dy * dy + dz * dz;
            if (d < best) {
                index[i] = k;
                t[i] = f;
                best = d;
            }
        }
        distance[i] = sqrt(best);
    }
}

// Audit only. Obtain the installed renderer's exact fp32 covariance packing
// (including its FMA rounding) for visible rows of a scales/rotations call.
extern "C" int reference_covariance(int n, int w, int h, float fx, float fy, float *x,
                                    float *scales, float *rotations, float *op, float *sh,
                                    float *view, float *proj, float *eye, float *cov,
                                    char *workspace) {
    Pool a{workspace};
    auto xy = a.take<float2>(n), plane = a.take<float2>(n);
    auto z = a.take<float>(n), color = a.take<float>(3 * n);
    auto normal = a.take<float3>(n);
    auto conic = a.take<float4>(n);
    auto rad = a.take<int>(n);
    auto clamped = a.take<bool>(3 * n);
    auto counts = a.take<unsigned>(n);
    FORWARD::preprocess(n, 3, 16, x, (G *)scales, 1,
                        (glm::vec<4, float, glm::packed_highp> *)rotations, op, sh, clamped,
                        nullptr, nullptr, view, proj, (G *)eye, w, h, fx, fy, w / (2 * fx),
                        h / (2 * fy), rad, xy, z, plane, normal, cov, color, conic,
                        dim3((w + 15) / 16, (h + 15) / 16), counts, false);
    return cudaGetLastError();
}
