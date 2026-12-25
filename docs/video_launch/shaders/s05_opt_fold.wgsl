// Scene 05 — Optimizations 1 & 2: Isometric Gemma-4 Layer Stack (RMSNorm Folding) + FP8 Scale-Tick Caliper
// levels: x = stack_in (0->1), y = fold_spike (0->1), z = fp8_caliper (0->1), w = lock_notch (0->1)
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let s_in   = sat(lv.x);
    let fold   = sat(lv.y);
    let cal_in = sat(lv.z);
    let lock   = sat(lv.w);

    // 1. Isometric 22-Slab Transformer Layer Stack (Thinkingless 0:08 signature!)
    // Center-right upper deck: diagonal axis running down-right
    let stack_orig = vec2f(890.0, 295.0);
    let step_v = vec2f(36.0, 12.0);   // step along layer index
    let ax_a = vec2f(110.0, -56.0);   // diamond edge 1
    let ax_b = vec2f(110.0, 56.0);    // diamond edge 2

    // Connecting spine axis through the stack
    let sp0 = stack_orig - step_v * 2.0 + vec2f(0.0, 90.0);
    let sp1 = stack_orig + step_v * 23.0 + vec2f(0.0, 90.0);
    col = mix(col, COBALT, aa(sd_seg(p, sp0, sp1) - 1.15) * 0.72 * s_in);

    // Draw 22 slabs back-to-front
    for (var i = 0; i < 22; i = i + 1) {
        let fi = f32(i);
        let appear_i = smoothstep(fi / 24.0 * 0.65, fi / 24.0 * 0.65 + 0.18, s_in);
        if (appear_i > 0.01) {
            // Highlighted RMSNorm fusion groups (6 slabs pop cleanly upward!)
            let is_norm = (i == 5 || i == 7 || i == 9 || i == 11 || i == 13 || i == 15);
            let lift = select(0.0, 94.0 * smoothstep(0.0, 0.72, fold), is_norm);
            let c = stack_orig + step_v * fi + vec2f(0.0, 90.0 - lift);
            let q0 = c - ax_a * 0.5 - ax_b * 0.5;
            let q1 = c + ax_a * 0.5 - ax_b * 0.5;
            let q2 = c + ax_a * 0.5 + ax_b * 0.5;
            let q3 = c - ax_a * 0.5 + ax_b * 0.5;

            let d_slab = sd_quad(p, q0, q1, q2, q3);
            let m_slab = aa(d_slab);
            if (m_slab > 0.001) {
                var sc = select(vec3f(0.965, 0.974, 0.992), COBALT_WASH, is_norm);
                if (is_norm) {
                    sc = mix(sc, COBALT, hatch45(p, 7.5, 0.7) * 0.22);
                    // Inner geometric core square inside popped RMSNorm layer
                    let inner = sd_quad(p,
                        mix(c, q0, 0.42), mix(c, q1, 0.42), mix(c, q2, 0.42), mix(c, q3, 0.42));
                    sc = mix(sc, COBALT, aa(inner) * 0.72);
                }
                col = mix(col, sc, m_slab * appear_i * 0.96);
            }
            let e_slab = min(min(sd_seg(p, q0, q1), sd_seg(p, q1, q2)),
                             min(sd_seg(p, q2, q3), sd_seg(p, q3, q0)));
            let ecol = select(SLATE_LIGHT, COBALT, is_norm);
            col = mix(col, ecol, aa(e_slab - select(0.85, 1.35, is_norm)) * appear_i);
        }
    }

    // 44.6x Outlier Channel Bar Plot (left-top next to stack) folding smoothly into RMSNorm!
    let ch_x0 = 135.0; let ch_base_y = 544.0;
    col = mix(col, SLATE, aa(sd_seg(p, vec2f(ch_x0 - 14.0, ch_base_y), vec2f(ch_x0 + 425.0, ch_base_y)) - 1.0) * s_in);
    for (var k = 0; k < 16; k = k + 1) {
        let fk = f32(k);
        let bx = ch_x0 + fk * 26.0 + 10.0;
        let is_spike = (k == 6 || k == 11);
        let raw_h = select(28.0 + 18.0 * fract(sin(fk * 12.7) * 43.1), select(210.0, 148.0, k == 11), is_spike);
        let tamed_h = select(raw_h, 48.0, is_spike);
        let bh = mix(raw_h, tamed_h, smoothstep(0.15, 0.92, fold)) * s_in;
        let bd = sd_rbox(p - vec2f(bx, ch_base_y - bh * 0.5), vec2f(8.5, max(2.0, bh * 0.5)), 2.5);
        let bcol = select(COBALT_LIGHT, mix(ALERT, COBALT, smoothstep(0.25, 0.92, fold)), is_spike);
        col = mix(col, bcol, aa(bd) * 0.92 * s_in);
        col = mix(col, select(COBALT_DARK, mix(ALERT, COBALT_DARK, fold), is_spike), stroke(bd, 0.75) * 0.7 * s_in);
    }

    // 2. Precision FP8 UE4M3FN Vernier Scale-Tick Caliper (bottom-right card!)
    if (cal_in > 0.01) {
        let cx0 = 760.0; let cx1 = 1815.0; let cy = 838.0;
        let card = sd_rbox(p - vec2f((cx0 + cx1) * 0.5, cy), vec2f((cx1 - cx0) * 0.5, 134.0), 8.0);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(card) * 0.95 * cal_in);
        col = mix(col, GRID_MAJ, stroke(card, 1.1) * cal_in);

        let rx0 = 830.0; let rx1 = 1755.0;
        let ry = cy + 44.0;
        // Error curve above the FP8 ruler (clear valley at x = 0.62)
        if (p.x >= rx0 && p.x <= rx1 && p.y <= ry && p.y >= cy - 88.0) {
            let u = (p.x - rx0) / (rx1 - rx0);
            let err_val = 0.14 + 1.85 * pow(u - 0.615, 2.0) + 0.055 * sin(u * 21.0);
            let curve_y = ry - 12.0 - sat(err_val) * 112.0;
            // Subtle cobalt wash under curve
            if (p.y > curve_y) {
                col = mix(col, COBALT_WASH, 0.36 * cal_in);
            }
            col = mix(col, COBALT, aa(abs(p.y - curve_y) - 1.5) * 0.9 * cal_in);
        }

        // Ruler spine + 15 non-uniform representable FP8 UE4M3FN ticks
        col = mix(col, INK, aa(sd_seg(p, vec2f(rx0, ry), vec2f(rx1, ry)) - 1.2) * 0.85 * cal_in);
        for (var j = 0; j < 15; j = j + 1) {
            let fj = f32(j) / 14.0;
            // Slightly non-uniform exponent-mantissa tick spacing
            let tx = mix(rx0, rx1, pow(fj, 1.12));
            let th = select(12.0, 20.0, (j % 3) == 0);
            col = mix(col, SLATE, aa(sd_seg(p, vec2f(tx, ry - th * 0.5), vec2f(tx, ry + th * 0.5)) - 1.0) * cal_in);
        }

        // Fixed pegs: amax/6 (u=0.22) and amax/4 (u=0.40) -> hollow slate pins
        let x_six  = mix(rx0, rx1, 0.22);
        let x_four = mix(rx0, rx1, 0.40);
        let x_opt  = mix(rx0, rx1, 0.615);
        col = draw_dashed(col, p, vec2f(x_six, ry - 86.0), vec2f(x_six, ry + 18.0), 0.95, 7.0, SLATE, 0.8 * cal_in);
        col = draw_dashed(col, p, vec2f(x_four, ry - 86.0), vec2f(x_four, ry + 18.0), 0.95, 7.0, SLATE, 0.8 * cal_in);
        col = mix(col, PAPER, aa(length(p - vec2f(x_six, ry)) - 6.5) * cal_in);
        col = mix(col, SLATE, stroke(length(p - vec2f(x_six, ry)) - 6.5, 1.5) * cal_in);
        col = mix(col, PAPER, aa(length(p - vec2f(x_four, ry)) - 6.5) * cal_in);
        col = mix(col, SLATE, stroke(length(p - vec2f(x_four, ry)) - 6.5, 1.5) * cal_in);

        // Glossy cobalt caliper marble sweeping across ticks and locking dead-center on x_opt!
        let scan_u = mix(0.22, 0.615, smoothstep(0.0, 0.85, lock)) + 0.04 * sin(lock * 14.0) * (1.0 - lock);
        let mx = mix(rx0, rx1, scan_u);
        let my = ry - 12.0 - sat(0.14 + 1.85 * pow(scan_u - 0.615, 2.0)) * 112.0;
        col = mix(col, COBALT, aa(sd_seg(p, vec2f(mx, my), vec2f(mx, ry + 16.0)) - 1.45) * cal_in);
        col = draw_marble(col, p, vec2f(mx, my), 12.5 * cal_in, COBALT, COBALT_DARK);
    }
    return col;
}
