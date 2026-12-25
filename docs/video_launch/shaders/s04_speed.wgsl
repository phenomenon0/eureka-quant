// Scene 04 — Real Hardware Speed (RTX 3090 Inkling-2-Mini 1.69x + <12 GB VRAM + Unmodified vLLM)
// levels: x = sq20_in (0->1), y = euq_speed (0->1), z = vram_clear (0->1), w = vllm_card (0->1)
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let r_sq   = sat(lv.x);
    let r_euq  = sat(lv.y);
    let r_vram = sat(lv.z);
    let r_vllm = sat(lv.w);

    // 1. Isometric Speed Comparison Bars (upper center-right, 0 -> 240 tok/s)
    let u_dir = normalize(vec2f(0.962, -0.273));
    let v_dir = normalize(vec2f(0.273, 0.962));
    let orig = vec2f(755.0, 425.0);
    let px_per_tok = 4.15; // 240 tok/s -> 996 px

    // Speed ruler underneath
    let r_orig = orig + v_dir * 138.0;
    col = mix(col, SLATE, aa(sd_seg(p, r_orig, r_orig + u_dir * (240.0 * px_per_tok)) - 1.0) * 0.8);
    for (var i = 0; i <= 4; i = i + 1) {
        let tk = f32(i) * 60.0;
        let tp = r_orig + u_dir * (tk * px_per_tok);
        col = mix(col, SLATE, aa(sd_seg(p, tp, tp + v_dir * 10.0) - 1.0) * 0.85);
        col = draw_dashed(col, p, tp, tp - v_dir * 200.0, 0.65, 10.0, GRID_MAJ, 0.72);
    }

    // SQ-20 bar (108.2 plain -> 126.2 Tree-5)
    if (r_sq > 0.01) {
        let l_sq_spec = 126.2 * px_per_tok * r_sq;
        let l_sq_plain = 108.2 * px_per_tok * r_sq;
        let o_sq = orig - v_dir * 45.0;
        col = draw_iso_bar(col, p, o_sq, u_dir, v_dir, l_sq_spec, 46.0, 18.0,
                           SLATE_FILL, SLATE_LIGHT, SLATE, SLATE_LIGHT, 0.0);
        col = draw_iso_bar(col, p, o_sq, u_dir, v_dir, l_sq_plain, 46.0, 18.0,
                           COBALT_WASH, SLATE_LIGHT, SLATE, SLATE, 0.0);
        let m_sq = o_sq + u_dir * l_sq_spec + v_dir * 23.0 + vec2f(0.0, -20.0);
        col = draw_marble(col, p, m_sq, 14.0, SLATE_LIGHT, SLATE);
    }

    // EUQ-iMix-TURBO bar (181.9 plain -> 212.8 Tree-5!)
    if (r_euq > 0.01) {
        let l_e_spec = 212.8 * px_per_tok * r_euq;
        let l_e_plain = 181.9 * px_per_tok * r_euq;
        let o_e = orig + v_dir * 48.0;
        col = draw_iso_bar(col, p, o_e, u_dir, v_dir, l_e_spec, 54.0, 24.0,
                           COBALT_WASH, COBALT_LIGHT, COBALT, COBALT, 1.0);
        col = draw_iso_bar(col, p, o_e, u_dir, v_dir, l_e_plain, 54.0, 24.0,
                           COBALT_LIGHT, COBALT, COBALT_DARK, COBALT_DARK, 1.0);
        let m_e = o_e + u_dir * l_e_spec + v_dir * 27.0 + vec2f(0.0, -26.0);
        col = draw_marble(col, p, m_e, 17.5, COBALT, COBALT_DARK);
    }

    // 2. Architectural 12 GB VRAM Ruler Card (middle-right)
    if (r_vram > 0.01) {
        let bx0 = 760.0; let bx1 = 1810.0; let by = 685.0;
        let card = sd_rbox(p - vec2f((bx0 + bx1) * 0.5, by), vec2f((bx1 - bx0) * 0.5, 86.0), 8.0);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(card) * 0.94 * r_vram);
        col = mix(col, GRID_MAJ, stroke(card, 1.1) * r_vram);

        let rx0 = 965.0; let rx1 = 1765.0; // 0 -> 24 GB
        let x12 = mix(rx0, rx1, 12.0 / 24.0);
        // SQ-20 19.35 GiB bar
        let w_sq = (19.35 / 24.0) * (rx1 - rx0) * r_vram;
        let d_bsq = sd_rbox(p - vec2f(rx0 + w_sq * 0.5, by - 26.0), vec2f(max(2.0, w_sq * 0.5), 11.0), 3.0);
        col = mix(col, SLATE_FILL, aa(d_bsq) * r_vram);
        col = mix(col, SLATE, stroke(d_bsq, 0.9) * r_vram);

        // EUQ-TURBO 11.84 GiB bar (stops cleanly LEFT of 12 GB line!)
        let w_euq = (11.84 / 24.0) * (rx1 - rx0) * r_vram;
        let d_beuq = sd_rbox(p - vec2f(rx0 + w_euq * 0.5, by + 26.0), vec2f(max(2.0, w_euq * 0.5), 13.0), 3.0);
        col = mix(col, COBALT, aa(d_beuq) * r_vram);
        col = mix(col, COBALT_LIGHT, aa(d_beuq) * hatch45(p, 8.0, 0.7) * 0.25 * r_vram);

        // Bold vertical 12 GB threshold line (stops cleanly below top label)
        col = draw_dashed(col, p, vec2f(x12, by - 46.0), vec2f(x12, by + 62.0), 1.35, 8.0, COBALT_DARK, 0.92 * r_vram);
        col = draw_marble(col, p, vec2f(rx0 + w_euq, by + 26.0), 9.0 * r_vram, COBALT, COBALT_DARK);
    }

    // 3. Unmodified vLLM 0.15.0 Serving Proof Strip (bottom-right)
    if (r_vllm > 0.01) {
        let vc_card = sd_rbox(p - vec2f(1285.0, 892.0), vec2f(525.0, 74.0), 8.0);
        col = mix(col, vec3f(0.996, 0.998, 1.0), aa(vc_card) * 0.95 * r_vllm);
        col = mix(col, COBALT, stroke(vc_card, 1.25) * 0.75 * r_vllm);
        let stripe_l = sd_box(p - vec2f(764.0, 892.0), vec2f(3.5, 68.0));
        col = mix(col, COBALT, aa(stripe_l) * r_vllm);
    }
    return col;
}
