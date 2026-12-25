// Scene 03 — Size vs Accuracy Pareto Frontier (Exact Thinkingless 0:19-0:22 Hatched Step Plot!)
// levels: x = base_pts (0->1), y = euq4_pt (0->1), z = euq12g_pt (0->1), w = hatch_frontier (0->1)
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let show_base = sat(lv.x);
    let show_euq4 = sat(lv.y);
    let show_12g  = sat(lv.z);
    let show_fr   = sat(lv.w);

    // Chart plot bounds (center-right architectural canvas)
    let x0 = 830.0; let x1 = 1815.0;   // Size GiB (text-only): 10.0 GiB -> 15.5 GiB
    let y0 = 805.0; let y1 = 215.0;    // KL Fidelity (lower KL = HIGHER on Y!): 0.22 (bottom) -> 0.06 (top)

    // White chart sheet with thin hairline border
    let sheet = sd_rbox(p - vec2f((x0 + x1) * 0.5, (y0 + y1) * 0.5),
                        vec2f((x1 - x0) * 0.5, (y0 - y1) * 0.5), 4.0);
    col = mix(col, vec3f(0.996, 0.998, 1.0), aa(sheet) * 0.85);
    col = mix(col, GRID_MAJ, stroke(sheet, 1.0));

    // Internal blueprint gridlines
    for (var i = 1; i < 6; i = i + 1) {
        let gx = mix(x0, x1, f32(i) / 5.5);
        col = mix(col, GRID_MIN, aa(sd_seg(p, vec2f(gx, y0), vec2f(gx, y1)) - 0.6));
    }
    for (var j = 1; j < 5; j = j + 1) {
        let gy = mix(y0, y1, f32(j) / 4.0);
        col = mix(col, GRID_MIN, aa(sd_seg(p, vec2f(x0, gy), vec2f(x1, gy)) - 0.6));
    }

    // Coordinate mapping helpers:
    // size in [10.0, 15.5] -> [x0, x1]
    // kl   in [0.22, 0.06] -> [y0, y1]  (smaller KL = higher up!)
    let pt_rtn = vec2f(mix(x0, x1, (14.22 - 10.0) / 5.5), mix(y0, y1, (0.22 - 0.19209) / 0.16));
    let pt_46  = vec2f(mix(x0, x1, (14.22 - 10.0) / 5.5), mix(y0, y1, (0.22 - 0.18795) / 0.16));
    let pt_nvp = vec2f(mix(x0, x1, (14.22 - 10.0) / 5.5), mix(y0, y1, (0.22 - 0.09025) / 0.16));
    let pt_e4  = vec2f(mix(x0, x1, (13.51 - 10.0) / 5.5), mix(y0, y1, (0.22 - 0.08338) / 0.16));
    let pt_12g = vec2f(mix(x0, x1, (10.85 - 10.0) / 5.5), mix(y0, y1, (0.22 - 0.18375) / 0.16));

    // Hatched Pareto-frontier step region (Thinkingless 0:21 exact signature!)
    // Steps from EUQ-12G (10.85, 0.1838) -> step right to 13.51 -> jump up to EUQ-4 (13.51, 0.0834) -> extend right to 14.22
    if (show_fr > 0.01) {
        let in_step1 = (p.x >= pt_12g.x && p.x <= pt_e4.x && p.y >= pt_12g.y && p.y <= y0);
        let in_step2 = (p.x >= pt_e4.x && p.x <= pt_nvp.x && p.y >= pt_e4.y && p.y <= y0);
        if (in_step1 || in_step2) {
            let reveal_x = mix(pt_e4.x, pt_12g.x, show_fr);
            let mask_r = smoothstep(reveal_x - 16.0, reveal_x + 16.0, p.x);
            let h = hatch45(p, 9.0, 0.85);
            col = mix(col, COBALT_WASH, 0.58 * mask_r * show_fr);
            col = mix(col, COBALT_LIGHT, h * 0.45 * mask_r * show_fr);
        }
        // Bold stepped cobalt frontier curve
        let s1 = sd_seg(p, vec2f(pt_12g.x, y0), pt_12g);
        let s2 = sd_seg(p, pt_12g, vec2f(pt_e4.x, pt_12g.y));
        let s3 = sd_seg(p, vec2f(pt_e4.x, pt_12g.y), pt_e4);
        let s4 = sd_seg(p, pt_e4, vec2f(pt_nvp.x, pt_e4.y));
        let curve = min(min(s1, s2), min(s3, s4));
        col = mix(col, COBALT, aa(curve - 1.65) * show_fr);
    }

    // Dashed grey baseline connecting NVFP4-RTN and 4/6
    if (show_base > 0.01) {
        col = draw_dashed(col, p, vec2f(pt_46.x, y0), pt_46, 1.0, 9.0, SLATE, 0.72 * show_base);
        col = draw_dashed(col, p, vec2f(x0, pt_46.y), pt_46, 1.0, 9.0, SLATE, 0.55 * show_base);
        // Hollow circles for NVFP4-RTN and NVFP4-4/6
        let d_rtn = length(p - pt_rtn) - 8.5;
        let d_46  = length(p - pt_46) - 9.5;
        col = mix(col, PAPER, aa(d_rtn) * show_base);
        col = mix(col, SLATE, stroke(d_rtn, 1.5) * show_base);
        col = mix(col, PAPER, aa(d_46) * show_base);
        col = mix(col, INK, stroke(d_46, 1.6) * show_base);
    }

    // Vertical -3.37 GiB size-saving arrow between EUQ-12G (10.85) and NVFP4-4/6 (14.22)
    if (show_12g > 0.05) {
        let ay = pt_12g.y - 46.0;
        let x_end = mix(pt_46.x, pt_12g.x, show_12g);
        col = mix(col, COBALT, aa(sd_seg(p, vec2f(pt_46.x, ay), vec2f(x_end, ay)) - 1.5) * show_12g);
        col = draw_dashed(col, p, pt_12g, vec2f(pt_12g.x, ay - 6.0), 0.9, 8.0, COBALT, 0.8 * show_12g);
        col = draw_dashed(col, p, pt_46, vec2f(pt_46.x, ay - 6.0), 0.9, 8.0, SLATE, 0.7 * show_12g);
        col = mix(col, COBALT, aa(sd_seg(p, vec2f(x_end, ay - 7.0), vec2f(x_end, ay + 7.0)) - 1.4) * show_12g);
        col = mix(col, COBALT, aa(sd_seg(p, vec2f(pt_46.x, ay - 7.0), vec2f(pt_46.x, ay + 7.0)) - 1.4) * show_12g);
    }

    // Glossy cobalt spheres on Eureka's frontier points!
    if (show_base > 0.15) {
        col = draw_marble(col, p, pt_nvp, 11.5 * show_base, COBALT_LIGHT, COBALT);
    }
    if (show_euq4 > 0.01) {
        col = draw_marble(col, p, pt_e4, 15.5 * show_euq4, COBALT, COBALT_DARK);
    }
    if (show_12g > 0.01) {
        col = draw_marble(col, p, pt_12g, 14.5 * show_12g, COBALT, COBALT_DARK);
    }

    // Crisp axis lines
    col = mix(col, INK, aa(sd_seg(p, vec2f(x0, y0), vec2f(x1, y0)) - 1.1) * 0.85);
    col = mix(col, INK, aa(sd_seg(p, vec2f(x0, y0), vec2f(x0, y1)) - 1.1) * 0.85);
    return col;
}
