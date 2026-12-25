// Scene 02 — Gemma-4-26B Head-to-Head vs NVFP4 & Four-Over-Six (Isometric 3D Hatched Race Bars)
// levels: x = bar_rtn_46 (0->1), y = bar_euq (0->1), z = dim_delta (0->1), w = secondary_meters (0->1)
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let r_base = sat(lv.x);
    let r_euq = sat(lv.y);
    let show_dim = sat(lv.z);
    let show_sub = sat(lv.w);

    // Isometric tilted race-bar axis (exact Thinkingless 0:16-0:18 geometry!)
    let u_dir = normalize(vec2f(0.952, -0.306));   // runs gently uphill right
    let v_dir = normalize(vec2f(0.306, 0.952));    // perpendicular downward-right
    let base_orig = vec2f(715.0, 560.0);
    let scale_px = 4750.0; // 0.20 KL -> 950 px

    // Calibrated ruler line underneath all 3 bars
    let ruler_orig = base_orig + v_dir * 208.0;
    let ruler_len = 0.22 * scale_px;
    let ruler_end = ruler_orig + u_dir * ruler_len;
    col = mix(col, SLATE, aa(sd_seg(p, ruler_orig, ruler_end) - 1.0) * 0.78);
    // Ruler ticks (0.00, 0.05, 0.10, 0.15, 0.20)
    for (var i = 0; i <= 4; i = i + 1) {
        let frac = f32(i) * 0.05;
        let tp = ruler_orig + u_dir * (frac * scale_px);
        col = mix(col, SLATE, aa(sd_seg(p, tp, tp + v_dir * 12.0) - 1.0) * 0.85);
        // Subtle vertical guide grid across bar deck
        col = draw_dashed(col, p, tp, tp - v_dir * 250.0, 0.65, 10.0, GRID_MAJ, 0.72);
    }

    // Values: NVFP4-RTN = 0.19209, NVFP4-4/6 = 0.18795, EUQ-NVFP4 = 0.09025
    let l_rtn = 0.19209 * scale_px * r_base;
    let l_46  = 0.18795 * scale_px * r_base;
    let l_euq = 0.09025 * scale_px * r_euq;

    let orig_rtn = base_orig - v_dir * 96.0;
    let orig_46  = base_orig + v_dir * 8.0;
    let orig_euq = base_orig + v_dir * 112.0;

    // Draw back-to-front (RTN -> 4/6 -> EUQ hero)
    if (r_base > 0.01) {
        col = draw_iso_bar(col, p, orig_rtn, u_dir, v_dir, l_rtn, 52.0, 22.0,
                           SLATE_FILL, SLATE_LIGHT, SLATE, SLATE_LIGHT, 0.0);
        let m_rtn = orig_rtn + u_dir * l_rtn + v_dir * 26.0 + vec2f(0.0, -24.0);
        col = draw_marble(col, p, m_rtn, 15.0, SLATE_LIGHT, SLATE);

        col = draw_iso_bar(col, p, orig_46, u_dir, v_dir, l_46, 52.0, 22.0,
                           COBALT_WASH, SLATE_LIGHT, SLATE, COBALT_LIGHT, 0.0);
        let m_46 = orig_46 + u_dir * l_46 + v_dir * 26.0 + vec2f(0.0, -24.0);
        col = draw_marble(col, p, m_46, 15.5, COBALT_LIGHT, SLATE);
    }

    if (r_euq > 0.01) {
        col = draw_iso_bar(col, p, orig_euq, u_dir, v_dir, l_euq, 58.0, 26.0,
                           COBALT_LIGHT, COBALT, COBALT_DARK, COBALT_DARK, 1.0);
        let m_euq = orig_euq + u_dir * l_euq + v_dir * 29.0 + vec2f(0.0, -28.0);
        col = draw_marble(col, p, m_euq, 18.0, COBALT, COBALT_DARK);
    }

    // Architectural -52% KL dimension bracket between EUQ (0.090) and 4/6 (0.188)!
    if (show_dim > 0.01) {
        let a_euq = orig_euq + u_dir * (0.09025 * scale_px) + v_dir * 28.0;
        let a_46  = orig_46  + u_dir * (0.18795 * scale_px) + v_dir * 28.0;
        let b_euq = orig_euq + u_dir * (0.09025 * scale_px) + v_dir * 110.0;
        let b_46  = orig_euq + u_dir * (0.18795 * scale_px) + v_dir * 110.0;
        let b_mid = mix(b_euq, b_46, show_dim);

        // Soft shaded savings zone between EUQ end and 4/6 end
        let zone_d = sd_quad(p,
            orig_euq + u_dir * (0.09025 * scale_px),
            orig_euq + u_dir * (0.18795 * scale_px),
            orig_euq + u_dir * (0.18795 * scale_px) + v_dir * 58.0,
            orig_euq + u_dir * (0.09025 * scale_px) + v_dir * 58.0);
        col = mix(col, COBALT_WASH, aa(zone_d) * 0.55 * show_dim);
        col = mix(col, COBALT_LIGHT, aa(zone_d) * hatch45(p, 10.0, 0.8) * 0.45 * show_dim);

        // Drop lines + bold cobalt callout arrow
        col = mix(col, COBALT, aa(sd_seg(p, a_euq - v_dir * 150.0, b_euq) - 1.25) * show_dim);
        col = draw_dashed(col, p, a_46, b_46, 1.0, 9.0, COBALT, 0.85 * show_dim);
        col = mix(col, COBALT, aa(sd_seg(p, b_euq, b_mid) - 1.65) * show_dim);
        // Arrow ticks
        col = mix(col, COBALT, aa(sd_seg(p, b_euq - v_dir * 8.0, b_euq + v_dir * 8.0) - 1.4) * show_dim);
        col = mix(col, COBALT, aa(sd_seg(p, b_mid - v_dir * 8.0, b_mid + v_dir * 8.0) - 1.4) * show_dim);
    }

    // Secondary crisp proof cards at bottom-right (Top-1 97.5% & +3.24 dB valSQNR)
    if (show_sub > 0.01) {
        let card1 = sd_rbox(p - vec2f(1020.0, 912.0), vec2f(270.0, 74.0), 8.0);
        let card2 = sd_rbox(p - vec2f(1585.0, 912.0), vec2f(250.0, 74.0), 8.0);
        col = mix(col, vec3f(1.0), aa(card1) * 0.92 * show_sub);
        col = mix(col, GRID_MAJ, stroke(card1, 1.1) * show_sub);
        col = mix(col, vec3f(1.0), aa(card2) * 0.92 * show_sub);
        col = mix(col, GRID_MAJ, stroke(card2, 1.1) * show_sub);
        // Crisp cobalt accent top rules on both proof cards
        let top1 = sd_box(p - vec2f(1020.0, 840.0), vec2f(266.0, 2.2));
        let top2 = sd_box(p - vec2f(1585.0, 840.0), vec2f(246.0, 2.2));
        col = mix(col, COBALT, (aa(top1) + aa(top2)) * show_sub);
    }
    return col;
}
