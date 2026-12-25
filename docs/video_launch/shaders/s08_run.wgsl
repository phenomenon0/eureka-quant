// Scene 08 — How To Run It + Swiss Closing Card (Exact Thinkingless 0:24-0:27 Homage!)
// levels: x = rail_in (0->1), y = cmd_card (0->1), z = matrix_emblem (0->1), w = settle
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let r_in  = sat(lv.x);
    let c_in  = sat(lv.y);
    let m_in  = sat(lv.z);

    // 1. Signature short cobalt horizontal line + resting glossy marble above title (Thinkingless 0:25!)
    let ry = 252.0;
    let rx0 = 112.0;
    let rx1 = mix(rx0, 248.0, r_in);
    col = mix(col, COBALT, aa(sd_seg(p, vec2f(rx0, ry), vec2f(rx1, ry)) - 1.6) * r_in);
    col = draw_marble(col, p, vec2f(rx1 + 18.0, ry), 14.5 * r_in, COBALT, COBALT_DARK);

    // 2. Clean architectural drafted terminal command card (left-bottom)
    if (c_in > 0.01) {
        let card = sd_rbox(p - vec2f(625.0, 692.0), vec2f(512.0, 148.0), 8.0);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(card) * 0.96 * c_in);
        col = mix(col, GRID_MAJ, stroke(card, 1.2) * c_in);
        let accent = sd_box(p - vec2f(116.0, 692.0), vec2f(3.5, 142.0));
        col = mix(col, COBALT, aa(accent) * c_in);
    }

    // 3. Geometric Cobalt Dot-Matrix Verification Lattice (right side, Thinkingless QR-card homage!)
    if (m_in > 0.01) {
        let box_c = vec2f(1525.0, 540.0);
        let box_r = 248.0;
        let frame = sd_box(p - box_c, vec2f(box_r, box_r));
        col = mix(col, vec3f(1.0), aa(frame) * 0.95 * m_in);
        col = mix(col, GRID_MAJ, stroke(frame, 1.1) * m_in);

        // Four cobalt corner registration dots (exact Thinkingless 0:25 detail!)
        for (var cy = -1; cy <= 1; cy = cy + 2) {
            for (var cx = -1; cx <= 1; cx = cx + 2) {
                let cp = box_c + vec2f(f32(cx) * box_r, f32(cy) * box_r);
                col = mix(col, COBALT, aa(sd_box(p - cp, vec2f(3.5, 3.5))) * m_in);
            }
        }

        // Crisp 15x15 deterministic architectural finder-matrix pattern
        let N = 15;
        let cell = (box_r * 1.72) / f32(N);
        let origin = box_c - vec2f(cell * f32(N) * 0.5);
        let local = p - origin;
        if (local.x >= 0.0 && local.y >= 0.0 && local.x < cell * f32(N) && local.y < cell * f32(N)) {
            let ix = i32(floor(local.x / cell));
            let iy = i32(floor(local.y / cell));
            let frac_p = local - (vec2f(f32(ix), f32(iy)) + vec2f(0.5)) * cell;
            // Finder patterns at TL, TR, BL corners (authentic geometric precision!)
            let in_tl = (ix < 5 && iy < 5);
            let in_tr = (ix >= N - 5 && iy < 5);
            let in_bl = (ix < 5 && iy >= N - 5);
            var on = false;
            var is_finder = false;
            if (in_tl || in_tr || in_bl) {
                is_finder = true;
                let fx = select(ix, ix - (N - 5), in_tr);
                let fy = select(iy, iy - (N - 5), in_bl);
                let ring = (fx == 0 || fx == 4 || fy == 0 || fy == 4);
                let core = (fx == 2 && fy == 2);
                on = ring || core;
            } else {
                let h = hash21(vec2f(f32(ix) + 19.0, f32(iy) + 37.0));
                // Clean diagonal gradient density echoing Thinkingless's QR dissolve!
                let diag = f32(ix + iy) / f32(2 * N);
                on = (h > 0.42 + 0.16 * diag);
            }
            if (on) {
                let rad = select(cell * 0.34, cell * 0.42, is_finder);
                let reveal = smoothstep(f32(ix + iy) / 34.0 * 0.7, f32(ix + iy) / 34.0 * 0.7 + 0.25, m_in);
                let d_cell = sd_rbox(frac_p, vec2f(rad * reveal, rad * reveal), select(2.5, 1.5, is_finder));
                let pulse = 0.88 + 0.12 * sin(t * 2.2 + f32(ix - iy) * 0.45);
                col = mix(col, mix(COBALT_DARK, COBALT, pulse), aa(d_cell) * reveal * m_in);
            }
        }
    }
    return col;
}
