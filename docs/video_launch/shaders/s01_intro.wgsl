// Scene 01 — Intro: Orbiting marble snaps to crisp cobalt rail -> Introducing Eureka Quant
// levels: x = orbit_progress (0->1), y = unwind_to_line (0->1), z = wave_pluck (0->1), w = title_glow
fn shot(p: vec2f, t: f32, lv: vec4f) -> vec3f {
    var col = paper_bg(p, t);

    let orb = sat(lv.x);
    let unwind = sat(lv.y);
    let pluck = sat(lv.z);
    let rail_y = 568.0;
    let center = vec2f(1245.0, 392.0);
    let base_r = 212.0;

    // 1. Horizontal baseline rail (always crisp from left edge)
    let rail_end_x = mix(center.x, 1495.0, unwind);
    // Standing wave pluck at the end of Scene 1 (Thinkingless 0:06 homage!)
    let wave_env = exp(-pow((p.x - 960.0) / 310.0, 2.0)) * pluck;
    let wave_amp = 105.0 * wave_env * sin(t * 14.0);
    let wave_y = rail_y + sin((p.x - 960.0) * 0.085) * wave_amp;

    if (p.x <= rail_end_x + 4.0) {
        // Subtle vertical standing-wave bars when plucked
        if (pluck > 0.02) {
            let pitch = 22.0;
            let bar_x = round(p.x / pitch) * pitch;
            if (bar_x > 520.0 && bar_x < 1400.0) {
                let env_b = exp(-pow((bar_x - 960.0) / 260.0, 2.0)) * pluck;
                let h_b = 115.0 * env_b * (0.75 + 0.25 * cos(t * 8.0 + bar_x * 0.03));
                let bd = sd_rbox(p - vec2f(bar_x, rail_y), vec2f(4.2, max(2.0, h_b)), 3.0);
                col = mix(col, COBALT_WASH, aa(bd) * 0.85);
                col = mix(col, COBALT, stroke(bd, 0.9) * 0.85);
            }
        }
        let d_rail = abs(p.y - mix(rail_y, wave_y, pluck * 0.25)) - 1.55;
        let rail_mask = aa(d_rail) * (1.0 - smoothstep(rail_end_x - 2.0, rail_end_x + 2.0, p.x));
        col = mix(col, COBALT, rail_mask * 0.95);
    }

    // 2. Nested 3D-tilted orbital rings (Everyday Q4 / Lossy sub-4b / NVFP4) unwinding into rail
    let ring_alpha = (1.0 - smoothstep(0.0, 0.82, unwind)) * smoothstep(0.0, 0.12, orb + 0.05);
    if (ring_alpha > 0.005) {
        let shrink = 1.0 - 0.55 * unwind;
        let rc = mix(center, vec2f(1380.0, rail_y - 26.0), unwind);
        for (var i = 0; i < 4; i = i + 1) {
            let fi = f32(i);
            let show_i = smoothstep(fi * 0.20, fi * 0.20 + 0.18, orb);
            if (show_i > 0.01) {
                let ang = fi * 0.58 + t * (0.18 + 0.06 * fi);
                let ca = cos(ang); let sa = sin(ang);
                let q = p - rc;
                let rq = vec2f(ca * q.x + sa * q.y, -sa * q.x + ca * q.y);
                let rx = base_r * shrink * (1.0 - 0.04 * fi);
                let ry = base_r * shrink * (0.94 - 0.16 * fi);
                // Smooth analytical ellipse distance approximation
                let k0 = length(rq / vec2f(rx, ry));
                let k1 = length(rq / vec2f(rx * rx, ry * ry));
                let de = k0 * (k0 - 1.0) / max(1e-5, k1);
                let ring_col = mix(COBALT_LIGHT, COBALT, select(0.25, 1.0, i == 0 || i == 3));
                col = mix(col, ring_col, stroke(de, 1.65) * ring_alpha * show_i * 0.92);
            }
        }
        // Tangent entry arc connecting rail into bottom of ring
        let tan_p = rc + vec2f(0.0, base_r * shrink * 0.94);
        let d_entry = sd_seg(p, vec2f(0.0, rail_y), vec2f(tan_p.x, rail_y));
        col = mix(col, COBALT, aa(d_entry - 1.55) * ring_alpha * 0.95);
    }

    // 3. Glossy cobalt marble (orbits fast -> settles smoothly onto end of rail!)
    let spin_a = t * 4.4 - 0.8;
    let orb_pos = center + vec2f(cos(spin_a) * base_r, sin(spin_a) * base_r * 0.94);
    let rest_pos = vec2f(rail_end_x, rail_y);
    let m_pos = mix(orb_pos, rest_pos, smoothstep(0.0, 0.88, unwind));
    let m_rad = mix(17.0, 14.5, unwind);

    // Subtle motion comet trail while orbiting
    if (ring_alpha > 0.05) {
        for (var k = 1; k <= 6; k = k + 1) {
            let fk = f32(k);
            let ta = spin_a - fk * 0.11;
            let tp = center + vec2f(cos(ta) * base_r, sin(ta) * base_r * 0.94);
            let td = length(p - tp) - (m_rad * (1.0 - fk * 0.11));
            col = mix(col, COBALT_LIGHT, aa(td) * (0.28 - fk * 0.04) * ring_alpha);
        }
    }

    col = draw_marble(col, p, m_pos, m_rad, COBALT, COBALT_DARK);
    return col;
}
