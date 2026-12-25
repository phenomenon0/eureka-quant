// Scene 07 — Verification & 81 Standalone Lean 4 Theorems (Isometric 9x9 Wafer — Thinkingless 0:13-0:14!)
// levels: x = wafer_in (0->1), y = fill_81 (0->1), z = reticle_lock (0->1), w = cards_in (0->1)
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let w_in   = sat(lv.x);
    let fill81 = sat(lv.y);
    let lock   = sat(lv.z);
    let cards  = sat(lv.w);

    // 1. Isometric 3D Drafting Wafer Board containing exact 9 x 9 = 81 Lean 4 Theorem Nodes!
    let orig = vec2f(1310.0, 445.0);
    let sc = 435.0;

    let top0 = iso(vec3f(-0.58, 0.0, -0.58), orig, sc);
    let top1 = iso(vec3f( 0.58, 0.0, -0.58), orig, sc);
    let top2 = iso(vec3f( 0.58, 0.0,  0.58), orig, sc);
    let top3 = iso(vec3f(-0.58, 0.0,  0.58), orig, sc);
    let thickness = vec2f(0.0, 26.0);

    // Soft grounded shadow
    let sh_d = sd_quad(p - vec2f(10.0, 40.0), top0, top1, top2, top3);
    col = mix(col, INK, (1.0 - smoothstep(-2.0, 22.0, sh_d)) * 0.08 * w_in);

    // Isometric board side faces
    let side_l = sd_quad(p, top3, top2, top2 + thickness, top3 + thickness);
    let side_r = sd_quad(p, top2, top1, top1 + thickness, top2 + thickness);
    col = mix(col, SLATE_FILL, aa(side_l) * w_in);
    col = mix(col, COBALT_WASH, aa(side_r) * w_in);

    // Top wafer plate
    let d_top = sd_quad(p, top0, top1, top2, top3);
    col = mix(col, vec3f(0.997, 0.998, 1.0), aa(d_top) * 0.96 * w_in);
    let e_board = min(
        min(min(sd_seg(p, top0, top1), sd_seg(p, top1, top2)),
            min(sd_seg(p, top2, top3), sd_seg(p, top3, top0))),
        min(min(sd_seg(p, top3 + thickness, top2 + thickness), sd_seg(p, top2 + thickness, top1 + thickness)),
            min(sd_seg(p, top3, top3 + thickness), sd_seg(p, top2, top2 + thickness))));
    col = mix(col, INK, aa(e_board - 1.05) * 0.72 * w_in);

    // 9 x 9 = 81 Lean Theorem Slots (Modules: 0..22 Hadamard, 23..70 QuantBit, 71..80 EuqCartridge)
    if (w_in > 0.01) {
        let bbox = sd_box(p - orig, vec2f(480.0, 290.0));
        if (bbox < 25.0) {
            let count_lit = fill81 * 81.0;
            for (var r = 0; r < 9; r = r + 1) {
                for (var c = 0; c < 9; c = c + 1) {
                    let idx = f32(r * 9 + c);
                    let u = (f32(c) - 4.0) * 0.112;
                    let v = (f32(r) - 4.0) * 0.112;
                    let pt = iso(vec3f(u, 0.0, v), orig, sc);
                    let lit = smoothstep(idx - 0.5, idx + 0.8, count_lit);
                    if (lit > 0.02) {
                        // Isometric diamond micro-tile for proved theorem!
                        let hs = 0.044;
                        let q0 = iso(vec3f(u - hs, 0.008 * lit, v - hs), orig, sc);
                        let q1 = iso(vec3f(u + hs, 0.008 * lit, v - hs), orig, sc);
                        let q2 = iso(vec3f(u + hs, 0.008 * lit, v + hs), orig, sc);
                        let q3 = iso(vec3f(u - hs, 0.008 * lit, v + hs), orig, sc);
                        let dt = sd_quad(p, q0, q1, q2, q3);
                        // Subtle module tint differentiation (all within pure cobalt family!)
                        let mcol = select(select(COBALT_LIGHT, COBALT, idx >= 23.0), COBALT_DARK, idx >= 71.0);
                        col = mix(col, mcol, aa(dt) * lit * 0.94);
                        // Crisp white specular edge on newly locked tile
                        let pulse = exp(-pow(count_lit - idx, 2.0) * 0.5);
                        col = mix(col, vec3f(1.0), aa(dt) * pulse * 0.45);
                    } else {
                        // Precision architectural empty dot (Thinkingless 0:13!)
                        let dd = length(p - pt) - 3.0;
                        col = mix(col, INK, aa(dd) * 0.65 * w_in);
                    }
                }
            }
            // Precision crosshair reticle locking onto the final 81st theorem tile
            if (lock > 0.01) {
                let last_pt = iso(vec3f(4.0 * 0.112, 0.01, 4.0 * 0.112), orig, sc);
                let rr = mix(64.0, 22.0, smoothstep(0.0, 0.8, lock));
                col = mix(col, COBALT, stroke(length(p - last_pt) - rr, 1.35) * lock);
                col = mix(col, COBALT, aa(sd_seg(p, last_pt - vec2f(rr + 12.0, 0.0), last_pt - vec2f(rr - 5.0, 0.0)) - 1.2) * lock);
                col = mix(col, COBALT, aa(sd_seg(p, last_pt + vec2f(rr - 5.0, 0.0), last_pt + vec2f(rr + 12.0, 0.0)) - 1.2) * lock);
                col = draw_marble(col, p, last_pt + vec2f(0.0, -14.0 * (1.0 - lock)), 9.5 * lock, COBALT, COBALT_DARK);
            }
        }
    }

    // 2. Bottom-right verification strip cards (Disjoint · 6/6 Exec · --verify 1e-7 · 81/81 Lean)
    if (cards > 0.01) {
        let strip = sd_rbox(p - vec2f(1310.0, 868.0), vec2f(505.0, 84.0), 8.0);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(strip) * 0.94 * cards);
        col = mix(col, GRID_MAJ, stroke(strip, 1.1) * cards);
        let bar_top = sd_box(p - vec2f(1310.0, 786.0), vec2f(501.0, 2.2));
        col = mix(col, COBALT, aa(bar_top) * cards);
    }
    return col;
}
