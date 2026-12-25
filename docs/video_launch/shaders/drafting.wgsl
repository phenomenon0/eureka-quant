// Shared Architectural Drafting Paper & Isometric 3D Foundation (WGSL)
// Style: Bright blueprint drafting paper (#F9FAFC), cobalt signal (#1D4ED8),
// charcoal ink (#13171E), single restrained vermilion accent (#DA4E16) for outlier spikes.
struct Controls { resTime: vec4f, frame: vec4f, levels: vec4f };
@group(0) @binding(0) var<uniform> vc: Controls;

const TAU: f32 = 6.28318530718;
const PAPER: vec3f = vec3f(0.976, 0.980, 0.988);
const PAPER_TILE: vec3f = vec3f(0.938, 0.953, 0.986);
const GRID_MIN: vec3f = vec3f(0.932, 0.942, 0.962);
const GRID_MAJ: vec3f = vec3f(0.865, 0.885, 0.922);
const INK: vec3f = vec3f(0.075, 0.090, 0.118);
const SLATE: vec3f = vec3f(0.490, 0.540, 0.630);
const SLATE_LIGHT: vec3f = vec3f(0.760, 0.795, 0.860);
const SLATE_FILL: vec3f = vec3f(0.910, 0.928, 0.960);
const COBALT: vec3f = vec3f(0.114, 0.306, 0.847);
const COBALT_DARK: vec3f = vec3f(0.055, 0.155, 0.540);
const COBALT_LIGHT: vec3f = vec3f(0.410, 0.568, 0.945);
const COBALT_WASH: vec3f = vec3f(0.860, 0.905, 0.988);
const ALERT: vec3f = vec3f(0.855, 0.306, 0.086);
const ALERT_WASH: vec3f = vec3f(0.985, 0.895, 0.855);

fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn aa(d: f32) -> f32 { return 1.0 - smoothstep(-0.85, 0.85, d); }
fn stroke(d: f32, half_w: f32) -> f32 { return aa(abs(d) - half_w); }

fn sd_box(p: vec2f, b: vec2f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
}

fn sd_rbox(p: vec2f, b: vec2f, r: f32) -> f32 {
    let q = abs(p) - (b - vec2f(r));
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sd_seg(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = sat(dot(pa, ba) / max(1e-6, dot(ba, ba)));
    return length(pa - ba * h);
}

fn sd_tri(p: vec2f, p0: vec2f, p1: vec2f, p2: vec2f) -> f32 {
    let e0 = p1 - p0; let e1 = p2 - p1; let e2 = p0 - p2;
    let v0 = p - p0; let v1 = p - p1; let v2 = p - p2;
    let pq0 = v0 - e0 * sat(dot(v0, e0) / max(1e-6, dot(e0, e0)));
    let pq1 = v1 - e1 * sat(dot(v1, e1) / max(1e-6, dot(e1, e1)));
    let pq2 = v2 - e2 * sat(dot(v2, e2) / max(1e-6, dot(e2, e2)));
    let s = sign(e0.x * e2.y - e0.y * e2.x);
    let d = min(min(
        vec2f(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
        vec2f(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))),
        vec2f(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * sign(d.y);
}

fn sd_quad(p: vec2f, a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> f32 {
    return min(sd_tri(p, a, b, c), sd_tri(p, a, c, d));
}

fn hatch45(p: vec2f, pitch: f32, w: f32) -> f32 {
    let u = (p.x + p.y) * 0.70710678;
    let d = abs(fract(u / pitch + 0.5) - 0.5) * pitch;
    return aa(d - w);
}

fn hatch_neg45(p: vec2f, pitch: f32, w: f32) -> f32 {
    let u = (p.x - p.y) * 0.70710678;
    let d = abs(fract(u / pitch + 0.5) - 0.5) * pitch;
    return aa(d - w);
}

fn iso(v: vec3f, origin: vec2f, sc: f32) -> vec2f {
    return origin + vec2f((v.x - v.z) * 0.8660254, (v.x + v.z) * 0.48 - v.y) * sc;
}

fn hash21(p: vec2f) -> f32 {
    var q = fract(p * vec2f(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

// Crisp architectural drafting paper background with subtle millimeter grid & soft tile washes
fn paper_bg(p: vec2f, t: f32) -> vec3f {
    var col = PAPER;
    // Soft architectural square grid tiles (signature Thinkingless motif)
    let tile_sz = 144.0;
    let tid = floor(p / tile_sz);
    let h1 = hash21(tid + vec2f(7.0, 13.0));
    let tile_wave = 0.5 + 0.5 * sin(t * 0.45 + h1 * TAU);
    if (h1 > 0.74) {
        col = mix(col, PAPER_TILE, (h1 - 0.74) * 2.1 * (0.65 + 0.35 * tile_wave));
    }
    // Minor 24px grid
    let g_min = min(abs(fract(p.x / 24.0 + 0.5) - 0.5) * 24.0,
                    abs(fract(p.y / 24.0 + 0.5) - 0.5) * 24.0);
    col = mix(col, GRID_MIN, aa(g_min - 0.45) * 0.55);
    // Major 144px grid
    let g_maj = min(abs(fract(p.x / tile_sz + 0.5) - 0.5) * tile_sz,
                    abs(fract(p.y / tile_sz + 0.5) - 0.5) * tile_sz);
    col = mix(col, GRID_MAJ, aa(g_maj - 0.6) * 0.75);
    // Tiny registration squares at select major intersections
    let cell_local = p - (round(p / tile_sz) * tile_sz);
    let node_h = hash21(round(p / tile_sz) + vec2f(31.0, 17.0));
    if (node_h > 0.80) {
        let dot_d = sd_box(cell_local, vec2f(2.4, 2.4));
        col = mix(col, COBALT_LIGHT, aa(dot_d) * 0.55);
    }
    // Ultra-gentle paper vignette (keeps center pure white)
    let uv = (p / vec2f(1920.0, 1080.0)) - vec2f(0.5);
    col *= (1.0 - 0.022 * dot(uv, uv));
    return col;
}

// Glossy 3D studio-lit marble (the Thinkingless kinetic protagonist!)
fn draw_marble(col_in: vec3f, p: vec2f, c: vec2f, r: f32, base_col: vec3f, dark_col: vec3f) -> vec3f {
    var col = col_in;
    // Soft grounded drop shadow
    let sp = (p - (c + vec2f(r * 0.12, r * 0.48))) / vec2f(r * 1.08, r * 0.42);
    let sh = exp(-dot(sp, sp) * 2.2) * 0.22;
    col = mix(col, INK, sh);

    let d = length(p - c) - r;
    let m = aa(d);
    if (m > 0.001) {
        let q = (p - c) / max(r, 1e-3);
        let z = sqrt(max(0.0, 1.0 - dot(q, q)));
        let n = normalize(vec3f(q.x, -q.y, z));
        let l1 = normalize(vec3f(-0.48, 0.62, 0.62));
        let l2 = normalize(vec3f(0.55, -0.45, 0.55));
        let diff = sat(dot(n, l1));
        let half1 = normalize(l1 + vec3f(0.0, 0.0, 1.0));
        let spec1 = pow(sat(dot(n, half1)), 42.0);
        let spec2 = pow(sat(dot(n, half1)), 8.0) * 0.28;
        let fres = pow(1.0 - sat(n.z), 3.0);
        let bounce = sat(dot(n, l2)) * 0.22;
        var s_col = mix(dark_col, base_col, 0.28 + 0.72 * diff);
        s_col += mix(base_col, vec3f(1.0), 0.72) * (spec2 + bounce * 0.4);
        s_col = mix(s_col, vec3f(1.0), sat(spec1 * 0.92));
        s_col = mix(s_col, mix(base_col, vec3f(1.0), 0.45), fres * 0.35);
        col = mix(col, s_col, m);
        // Subtle crisp outline
        col = mix(col, dark_col, stroke(d, 0.75) * 0.45);
    }
    return col;
}

// Dashed architectural line
fn draw_dashed(col_in: vec3f, p: vec2f, a: vec2f, b: vec2f, half_w: f32, pitch: f32, line_col: vec3f, alpha: f32) -> vec3f {
    let ba = b - a;
    let len = max(1e-5, length(ba));
    let dir = ba / len;
    let t_along = dot(p - a, dir);
    let d = sd_seg(p, a, b);
    let dash = step(0.42, fract(t_along / pitch));
    return mix(col_in, line_col, aa(d - half_w) * dash * alpha);
}

// Isometric 3D architectural bar (with hatched top face, shaded side, crisp ink outline)
fn draw_iso_bar(
    col_in: vec3f, p: vec2f, origin: vec2f, dir_u: vec2f, dir_v: vec2f,
    length_px: f32, width_px: f32, height_px: f32,
    top_col: vec3f, front_col: vec3f, edge_col: vec3f, hatch_col: vec3f, is_hero: f32
) -> vec3f {
    var col = col_in;
    let L = max(4.0, length_px);
    let up = vec2f(0.0, -height_px);
    let p00 = origin;
    let p10 = origin + dir_u * L;
    let p01 = origin + dir_v * width_px;
    let p11 = p10 + dir_v * width_px;

    let t00 = p00 + up;
    let t10 = p10 + up;
    let t01 = p01 + up;
    let t11 = p11 + up;

    // Soft paper drop shadow under bar
    let sh_d = sd_quad(p - vec2f(6.0, 10.0), p00, p10, p11, p01);
    col = mix(col, INK, (1.0 - smoothstep(-2.0, 16.0, sh_d)) * 0.08);

    // Front-facing side (p01 -> p11 -> t11 -> t01)
    let df = sd_quad(p, p01, p11, t11, t01);
    let mf = aa(df);
    if (mf > 0.001) {
        let grad = sat(dot(p - p01, dir_u) / max(1.0, L));
        var fc = mix(front_col * 0.92, front_col * 1.06, grad);
        if (is_hero > 0.5) {
            fc = mix(fc, COBALT_DARK, hatch_neg45(p, 9.0, 0.8) * 0.20);
        }
        col = mix(col, fc, mf);
    }

    // End cap (p10 -> p11 -> t11 -> t10)
    let de = sd_quad(p, p10, p11, t11, t10);
    col = mix(col, front_col * 0.78, aa(de));

    // Top face (t00 -> t10 -> t11 -> t01) with blueprint diagonal hatching!
    let dt = sd_quad(p, t00, t10, t11, t01);
    let mt = aa(dt);
    if (mt > 0.001) {
        var tc = top_col;
        let h = hatch45(p, 8.5, 0.85);
        tc = mix(tc, hatch_col, h * (0.35 + 0.25 * is_hero));
        col = mix(col, tc, mt);
    }

    // Crisp architectural outlines
    let w = 0.85;
    let e_all = min(min(min(sd_seg(p, t00, t10), sd_seg(p, t10, t11)),
                        min(sd_seg(p, t11, t01), sd_seg(p, t01, t00))),
                    min(min(sd_seg(p, p01, p11), sd_seg(p, p11, t11)),
                        min(sd_seg(p, p01, t01), sd_seg(p, p10, t10))));
    col = mix(col, edge_col, aa(e_all - w) * 0.88);
    return col;
}
