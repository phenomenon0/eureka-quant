// Scene 06 — Optimizations 3 & 4: 3D Wireframe Hadamard Heightfield (Thinkingless 0:11!) + Silicon Split
// levels: x = mesh_in (0->1), y = fwht_smooth (0->1), z = silicon_in (0->1), w = m3_flip (0->1)
fn mesh_height(u: f32, v: f32, smooth_k: f32, t: f32) -> f32 {
    // Raw weight matrix: two brutal sharp outlier spikes!
    let s1 = 1.95 * exp(-(pow(u - 0.32, 2.0) + pow(v - 0.38, 2.0)) * 42.0);
    let s2 = 1.45 * exp(-(pow(u - 0.72, 2.0) + pow(v - 0.65, 2.0)) * 36.0);
    let raw_h = s1 + s2 + 0.08 * sin(u * 12.0) * cos(v * 12.0);
    // After Block-FWHT (H^2 = B*I) + 2 sweeps of weighted CD: smooth gentle Gaussian energy!
    let g1 = 0.56 * exp(-(pow(u - 0.50, 2.0) + pow(v - 0.50, 2.0)) * 4.2);
    let g2 = 0.14 * sin(u * 6.28 + t * 0.9) * sin(v * 6.28 - t * 0.7) * (1.0 - 0.4 * smooth_k);
    let smooth_h = g1 + 0.12 + g2 * 0.35;
    return mix(raw_h, smooth_h, smooth_k);
}

fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let m_in  = sat(lv.x);
    let rot_k = sat(lv.y);
    let sil   = sat(lv.z);
    let m3f   = sat(lv.w);

    // 1. TRUE 3D ISOMETRIC WIREFRAME HEIGHTFIELD SURFACE (exact Thinkingless 0:11 vibe!)
    let origin = vec2f(1290.0, 434.0);
    let grid_sc = 330.0;
    let N: i32 = 12;

    // Base isometric diamond slab underneath the heightfield
    let b0 = iso(vec3f(-0.52, -0.04, -0.52), origin, grid_sc);
    let b1 = iso(vec3f( 0.52, -0.04, -0.52), origin, grid_sc);
    let b2 = iso(vec3f( 0.52, -0.04,  0.52), origin, grid_sc);
    let b3 = iso(vec3f(-0.52, -0.04,  0.52), origin, grid_sc);
    let d_base = sd_quad(p, b0, b1, b2, b3);
    col = mix(col, vec3f(0.992, 0.995, 1.0), aa(d_base) * 0.92 * m_in);
    col = mix(col, SLATE_LIGHT, stroke(d_base, 1.1) * m_in);

    // Draw 12x12 projected wireframe + height-tinted shading!
    if (m_in > 0.01) {
        let bbox_d = sd_box(p - vec2f(1290.0, 345.0), vec2f(420.0, 290.0));
        if (bbox_d < 40.0) {
            let fn_f = f32(N);
            var min_wire: f32 = 1e6;
            var best_h: f32 = 0.0;
            for (var iy = 0; iy < N; iy = iy + 1) {
                for (var ix = 0; ix < N; ix = ix + 1) {
                    let u0 = f32(ix) / fn_f; let u1 = f32(ix + 1) / fn_f;
                    let v0 = f32(iy) / fn_f; let v1 = f32(iy + 1) / fn_f;
                    let h00 = mesh_height(u0, v0, rot_k, t) * 0.36 * m_in;
                    let h10 = mesh_height(u1, v0, rot_k, t) * 0.36 * m_in;
                    let h11 = mesh_height(u1, v1, rot_k, t) * 0.36 * m_in;
                    let h01 = mesh_height(u0, v1, rot_k, t) * 0.36 * m_in;

                    let q00 = iso(vec3f(u0 - 0.5, h00, v0 - 0.5), origin, grid_sc);
                    let q10 = iso(vec3f(u1 - 0.5, h10, v0 - 0.5), origin, grid_sc);
                    let q11 = iso(vec3f(u1 - 0.5, h11, v1 - 0.5), origin, grid_sc);
                    let q01 = iso(vec3f(u0 - 0.5, h01, v1 - 0.5), origin, grid_sc);

                    let dq = sd_quad(p, q00, q10, q11, q01);
                    let avg_h = (h00 + h10 + h11 + h01) * 0.25;
                    if (dq < 1.2) {
                        let hot = smoothstep(0.32, 0.72, avg_h) * (1.0 - smoothstep(0.15, 0.85, rot_k));
                        let peak_col = mix(COBALT, ALERT, hot);
                        let fill_c = mix(vec3f(0.96, 0.975, 0.998), peak_col, sat(avg_h * 1.15));
                        col = mix(col, fill_c, aa(dq) * 0.88);
                    }
                    let ew = min(sd_seg(p, q00, q10), sd_seg(p, q00, q01));
                    if (ew < min_wire) {
                        min_wire = ew;
                        best_h = avg_h;
                    }
                }
            }
            let hot_w = smoothstep(0.32, 0.72, best_h) * (1.0 - smoothstep(0.15, 0.85, rot_k));
            let wcol = mix(mix(SLATE_LIGHT, COBALT, sat(best_h * 1.4 + 0.2)), ALERT, hot_w);
            col = mix(col, wcol, aa(min_wire - 0.85) * 0.88 * m_in);
        }
    }

    // Marginal projection curves along lower-left and lower-right edges (Thinkingless 0:11!)
    if (m_in > 0.1) {
        let edge_l0 = b3 + vec2f(-18.0, 14.0);
        let edge_l1 = b2 + vec2f(-18.0, 14.0);
        let edge_r0 = b2 + vec2f(18.0, 14.0);
        let edge_r1 = b1 + vec2f(18.0, 14.0);
        col = mix(col, COBALT_LIGHT, aa(sd_seg(p, edge_l0, edge_l1) - 1.2) * 0.8 * m_in);
        col = mix(col, COBALT_LIGHT, aa(sd_seg(p, edge_r0, edge_r1) - 1.2) * 0.8 * m_in);
    }

    // 2. Silicon-Aware Planner Split Cards (bottom-right: NVIDIA CUDA vs Apple M3 Ultra)
    if (sil > 0.01) {
        let c1 = sd_rbox(p - vec2f(1020.0, 810.0), vec2f(245.0, 148.0), 8.0);
        let c2 = sd_rbox(p - vec2f(1555.0, 810.0), vec2f(245.0, 148.0), 8.0);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(c1) * 0.95 * sil);
        col = mix(col, COBALT, stroke(c1, 1.2) * 0.75 * sil);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(c2) * 0.95 * sil);
        col = mix(col, mix(ALERT, COBALT, m3f), stroke(c2, 1.25) * 0.85 * sil);

        // Mini proportional throughput bars inside each silicon card
        // Left card (CUDA): 3-bit prmt.b32 bar
        let b_cuda = sd_rbox(p - vec2f(960.0, 895.0), vec2f(155.0 * sil, 11.0), 3.0);
        col = mix(col, COBALT, aa(b_cuda) * sil);

        // Right card (Apple M3 Ultra): 3-bit cliff bar vs all-4-bit M3U-PEAK (+11.3%!)
        let b_m3_3b = sd_rbox(p - vec2f(1475.0, 865.0), vec2f(122.0 * sil, 9.0), 3.0);
        col = mix(col, mix(ALERT_WASH, SLATE_FILL, m3f), aa(b_m3_3b) * sil);
        col = mix(col, mix(ALERT, SLATE, m3f), stroke(b_m3_3b, 0.9) * sil);

        let b_m3_4b = sd_rbox(p - vec2f(1495.0, 902.0), vec2f(142.0 * max(0.01, m3f), 11.0), 3.0);
        col = mix(col, COBALT, aa(b_m3_4b) * m3f);
        col = draw_marble(col, p, vec2f(1495.0 + 142.0 * m3f, 902.0), 8.5 * m3f, COBALT, COBALT_DARK);
    }
    return col;
}
