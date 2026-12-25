/**
 * Eureka Quant — Smaller, Faster, Cleaner (1080p30)
 * Architectural Blueprint Drafting Style (bright drafting paper, cobalt marble & rail,
 * isometric 3D bars/layers/heightfield/Pareto/wafer) powered by Video Cortex WGSL + Vello.
 */
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import {
  h, Film, SceneSlide, FlexBox, Rect, Text, Easing, Transition,
  keyframes, shaderLayer,
} from "file:///home/omen/video-cortex/crates/vello-motion/bridge/dsl.mjs";
import { width, height, fps, shots, D, soundtrack, wgsl } from "./direction.mjs";

const fonts = {
  bold: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Bold.ttf",
  semi: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-SemiBold.ttf",
  book: "/usr/share/fonts/rsms-inter-fonts/Inter-Medium.ttf",
  mono: "/usr/share/fonts/iosevka-term-fonts/IosevkaTerm-Medium.ttf",
};

// Palette matched 1:1 with drafting.wgsl
const INK = "#13171E";
const SLATE = "#5F6B7E";
const FAINT = "#8894A8";
const COBALT = "#1D4ED8";
const COBALT_DARK = "#102A8F";
const ALERT = "#DA4E16";

const area = (left, top, width, height) => ({ position: "absolute", left, top, width, height });
const all = area(0, 0, width, height);

const track = (...pairs) => {
  pairs.forEach(([f, v], i) => {
    assert(Number.isFinite(v) && Number.isFinite(f), "Non-finite keyframe " + JSON.stringify(pairs));
    if (i > 0) assert(f > pairs[i - 1][0], "Non-monotonic keyframes " + JSON.stringify(pairs));
  });
  return keyframes(pairs.map(([frame, value, easing = Easing.easeInOutCubic]) => ({ frame, value, easing })));
};

function appear(from, until, len = 11, dy = 8) {
  if (from == null && until == null) return {};
  const pairs = from == null ? [] : [[from, 0, Easing.easeOutQuad], [from + len, 1]];
  if (until != null) {
    const startOut = Math.max(from == null ? 0 : from + len + 1, until - Math.min(9, len));
    if (startOut < until) {
      pairs.push([startOut, 1], [until, 0]);
    }
  }
  return {
    opacity: track(...pairs),
    transform: (dy && from != null)
      ? { translateY: track([from, dy, Easing.easeOutCubic], [from + len + 3, 0]) }
      : undefined,
  };
}

// Measure unkerned Skrifa advances to guarantee zero unintended wraps or out-of-bounds text.
const metrics = JSON.parse(execFileSync("python3", ["-B", "-c", `
import json, sys
from PIL import ImageFont
fonts = json.load(sys.stdin)
out = {}
for key, file in fonts.items():
    f = ImageFont.truetype(file, 2048, layout_engine=ImageFont.Layout.BASIC)
    chars = "".join(map(chr, range(32, 127))) + "·×–—→−≈≤αµ‖²"
    out[key] = {c: f.getlength(c) / 2048 for c in chars}
print(json.dumps(out))
`], { input: JSON.stringify(fonts) }));

function type(x, y, size, copy, opts = {}) {
  const text = String(copy);
  const {
    face = "bold", color = INK, align = "left",
    space = face === "mono" ? 0.25 : face === "book" ? -0.006 * size : -0.022 * size,
    from, until, len, dy, max = 1780,
  } = opts;
  const measured = [...text].reduce((v, c) => v + (metrics[face][c] ?? 0.6) * size + space, -space);
  const w = Math.ceil(measured + 12);
  const left = x - (align === "center" ? w * 0.5 : align === "right" ? w : 0);
  assert(
    size >= 22 && measured <= max && left >= 36 && left + w <= 1884 && y - size * 0.6 >= 24 && y + size * 0.7 <= 1058,
    "Type bounds failed: " + JSON.stringify({ text, size, x, y, left, w, max })
  );
  return (
    <Text
      style={area(left, y - size * 0.60, w, size * 1.35)}
      text={text}
      fontFamily={face}
      fontSize={size}
      lineHeight={1.2}
      letterSpacing={space}
      align={align}
      color={color}
      {...appear(from, until, len, dy)}
    />
  );
}

const mid = (x, y, size, copy, opts = {}) => type(x, y, size, copy, { ...opts, align: "center" });
const rtype = (x, y, size, copy, opts = {}) => type(x, y, size, copy, { ...opts, align: "right" });
const mono = (x, y, copy, opts = {}) => type(x, y, opts.size ?? 23, copy, { face: "mono", color: SLATE, ...opts });
const group = (children, from, until, len = 11, dy = 8) => (
  <FlexBox style={all} {...appear(from, until, len, dy)}>{children}</FlexBox>
);

// Top-margin Swiss telemetry bar (Thinkingless style: subtle faint mono left + right)
function topBar(leftText, rightText, from) {
  return group([
    mono(96, 60, leftText, { size: 22, color: FAINT }),
    mono(1824, 60, rightText, { size: 22, color: FAINT, align: "right" }),
  ], from, undefined, 10, 4);
}

// Bottom-left concise Swiss headline (3-7 words, crisp Inter SemiBold)
function caption(line1, line2, from, until) {
  return group([
    type(96, 868, 56, line1, { face: "semi", color: INK, max: 660 }),
    line2 && type(96, 938, 56, line2, { face: "semi", color: INK, max: 660 }),
  ], from, until, 12, 10);
}

const fragment = `
@fragment fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = pos.xy * vec2f(1920.0, 1080.0) / vc.resTime.xy;
    let rgb = shot(p, vc.resTime.w, vc.levels);
    return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}`;

function take(s, shaderName, mouse, body, picks, notes, transition = Transition.crossfade) {
  const { duration, overlap, fadeOut } = s;
  const inline = [wgsl("drafting"), wgsl(shaderName), fragment].join("\n");
  const meta = {
    title: s.title,
    speaker: "Enceladus",
    narration: s.narration,
    cameraNotes: notes,
    previewFrames: picks,
  };
  assert(picks.length === 3 && picks[0] >= overlap && picks[2] < (fadeOut ?? duration),
    `Invalid previewFrames for ${s.id}: ${JSON.stringify({ picks, overlap, fadeOut, duration })}`);
  return (
    <SceneSlide
      id={s.id}
      durationFrames={duration}
      overlapPrevFrames={overlap}
      transition={transition}
      bgColor="#F9FAFC"
      meta={meta}
      shader={shaderLayer({ inline, mouse })}
    >
      {group(body, null, fadeOut, 9, 0)}
    </SceneSlide>
  );
}

// =========================================================================
// SCENE 1 — INTRO (Orbiting marble -> horizontal cobalt rail -> Eureka Quant)
// =========================================================================
function scene1(s) {
  const { q, duration } = s;
  const mouse = [
    track([0, 0.15], [q.q4, 0.42], [q.sub4, 0.72], [q.nvfp4, 1.0]),
    track([0, 0], [q.why - 4, 0], [q.eureka + 12, 1]),
    track([0, 0], [q.smaller, 0], [q.smaller + 22, 0.85], [duration - 1, 0]),
    track([0, 0], [q.eureka, 0], [q.eureka + 16, 1]),
  ];
  const body = [
    topBar("EUQ v2.1  ·  Quantization Architecture", "Everyday Q4  ·  Sub-4-bit  ·  NVFP4", q.open),
    // Progressive Swiss opening lines (clear cleanly before center title!)
    group([
      type(96, 756, 54, "Nobody runs FP16 locally.", { face: "semi", from: q.open }),
      type(96, 828, 54, "Everyday Q4. Lossy sub-4-bit.", { face: "semi", color: SLATE, from: q.q4 }),
      type(96, 900, 54, "Or strong 4-bit like NVFP4.", { face: "semi", color: COBALT, from: q.nvfp4 }),
    ], q.open, q.why + 6, 10, 8),

    // Thinkingless 0:05 signature centered title above the horizontal cobalt rail!
    group([
      mid(960, 384, 30, "Introducing", { face: "book", color: SLATE }),
      mid(960, 474, 114, "Eureka Quant", { face: "bold", color: INK }),
      mid(960, 650, 38, "Smaller. Faster. Cleaner.", { face: "semi", color: COBALT, from: q.pushed }),
    ], q.eureka - 4, undefined, 14, 12),
  ];
  return take(s, "s01_intro", mouse, body, [q.q4 + 20, q.nvfp4 + 18, q.pushed + 30],
    "Glossy cobalt marble orbits rings representing Q4/sub-4b/NVFP4, snaps to crisp rail, reveals Eureka Quant.");
}

// =========================================================================
// SCENE 2 — FIDELITY HEAD-TO-HEAD (Gemma-4-26B vs NVFP4 & Four-Over-Six)
// =========================================================================
function scene2(s) {
  const { q } = s;
  const mouse = [
    track([0, 0], [q.rtn - 6, 0], [q.four6 + 24, 1]),
    track([0, 0], [q.kl - 6, 0], [q.kl + 26, 1]),
    track([0, 0], [q.half - 4, 0], [q.half + 24, 1]),
    track([0, 0], [q.prose - 4, 0], [q.db + 22, 1]),
  ];
  const body = [
    topBar("Gemma-4-26B-A4B-it  ·  48.07 GiB BF16", "Same 4.50 bpw  ·  0 runtime overhead", q.open),

    // Stat-first hero callout on left (right in front as metrics are explained!)
    group([
      type(96, 304, 116, D.gemmaKlStock, { color: COBALT }),
      type(96, 392, 34, "WikiText-2 KL  (−52%)", { face: "semi", color: INK }),
      mono(96, 442, "vs 0.192 NVFP4  ·  0.188 Four-Over-Six", { size: 22, color: SLATE }),
      type(96, 492, 27, "Half the probability drift from BF16.", { face: "book", color: SLATE, from: q.half }),
    ], q.kl - 4),

    // Isometric bar labels (cleanly positioned outside bar bodies)
    rtype(696, 462, 26, "NVFP4-RTN", { face: "semi", color: SLATE, from: q.rtn - 4 }),
    rtype(696, 562, 26, "NVFP4-4/6", { face: "semi", color: INK, from: q.four6 - 4 }),
    rtype(696, 668, 28, "EUQ-NVFP4", { face: "bold", color: COBALT, from: q.kl - 4 }),

    // Tip numeric values floating cleanly clear of spheres & drop-lines
    mid(1668, 198, 36, D.gemmaKlRtn, { face: "bold", color: SLATE, from: q.rtn + 10 }),
    mid(1658, 304, 36, D.gemmaKl46, { face: "bold", color: INK, from: q.four6 + 10 }),
    mid(1204, 444, 42, D.gemmaKlStock, { face: "bold", color: COBALT, from: q.kl + 12 }),

    // Architectural dimension callout (-52% KL)
    mid(1415, 706, 34, "−52% KL", { face: "bold", color: COBALT, from: q.half + 12 }),

    // Secondary stat cards at bottom-right (Top-1 97.5% & valSQNR +3.24 dB)
    group([
      type(782, 896, 50, D.gemmaTop1Prose, { color: COBALT }),
      type(966, 886, 25, "Prose Top-1  (−53% KL)", { face: "semi", color: INK }),
      mono(782, 952, "vs 94.4% NVFP4  ·  95.6% Four-Over-Six", { size: 22, color: SLATE }),
    ], q.top1 - 4),
    group([
      type(1366, 896, 50, D.gemmaSqnrGain, { color: COBALT }),
      type(1612, 886, 25, "Held-out SQNR", { face: "semi", color: INK }),
      mono(1366, 952, "24.29 vs 20.59 / 21.05 dB", { size: 22, color: SLATE }),
    ], q.db - 6),

    caption("Half the drift.", "Same 4.50 bits.", q.euq),
  ];
  return take(s, "s02_fidelity", mouse, body, [q.four6 + 18, q.half + 24, q.db + 26],
    "Three isometric hatched bars race out with rolling spheres; -52% KL arrow + Top-1/SQNR cards appear.");
}

// =========================================================================
// SCENE 3 — SIZE vs FIDELITY PARETO FRONTIER (EUQ-4 & EUQ-12G)
// =========================================================================
function scene3(s) {
  const { q } = s;
  const mouse = [
    track([0, 0], [q.open + 6, 0], [q.open + 28, 1]),
    track([0, 0], [q.kl083 - 6, 0], [q.kl083 + 22, 1]),
    track([0, 0], [q.euq12g - 4, 0], [q.save + 20, 1]),
    track([0, 0], [q.save - 4, 0], [q.beat + 20, 1]),
  ];
  const body = [
    topBar("Gemma-4-26B  ·  Size vs Drift", "48.07 GiB BF16 → 10.85 GiB text", q.open),

    // Left-column crisp stat callouts (completely clear of chart x=830..1760)
    group([
      mono(96, 232, "EUQ-4  ·  4.25 bpw  ·  13.51 GiB text", { size: 22, color: COBALT }),
      type(96, 304, 78, "0.083 KL", { color: COBALT }),
      type(96, 368, 28, "−56% drift  ·  H = 0.813 (BF16 0.815)", { face: "book", color: SLATE }),
    ], q.kl083 - 8),

    group([
      mono(96, 488, "EUQ-12G  ·  3.32 bpw  ·  10.85 GiB text", { size: 22, color: COBALT }),
      type(96, 560, 78, "−3.37 GiB", { color: INK }),
      type(96, 624, 28, "0.184 KL  ·  beats 4.50-bit 4/6 (0.188)", { face: "book", color: SLATE }),
    ], q.euq12g - 4),

    // Axis titles & clean ticks around chart [x: 830..1815, y: 215..805]
    mono(1322, 882, "Text-only model size (GiB)   ← smaller is better", { size: 22, color: SLATE, align: "center" }),
    mono(830, 190, "Higher fidelity (lower KL) ↑", { size: 22, color: SLATE }),
    ...["10", "11", "12", "13", "14", "15"].map((lbl, i) =>
      mono(830 + (985 / 5.5) * i, 838, lbl, { size: 22, color: FAINT, align: "center" })
    ),
    ...["0.22", "0.18", "0.14", "0.10", "0.06"].map((lbl, i) =>
      mono(812, 805 - 147.5 * i, lbl, { size: 22, color: FAINT, align: "right" })
    ),

    // Point callouts (computed for x1 = 1815: pt_e4=(1459,301), pt_nvp=(1586,326), pt_46=(1586,687), pt_12g=(982,671))
    rtype(1426, 282, 26, "EUQ-4 · 0.083", { face: "bold", color: COBALT, from: q.kl083 }),
    mono(1608, 326, "EUQ-NVFP4 · 0.090", { size: 22, color: COBALT, from: q.open + 14 }),
    mono(1608, 678, "NVFP4-4/6 · 0.188", { size: 22, color: INK, from: q.open + 10 }),
    mono(1608, 718, "NVFP4-RTN · 0.192", { size: 22, color: SLATE, from: q.open + 10 }),
    type(1004, 716, 25, "EUQ-12G · 10.85 GiB", { face: "bold", color: COBALT, from: q.euq12g }),
    mid(1284, 594, 30, "−3.37 GiB vs NVFP4", { face: "bold", color: COBALT, from: q.save }),

    caption("Shifts the", "Pareto frontier.", q.open),
  ];
  return take(s, "s03_pareto", mouse, body, [q.kl083 + 18, q.euq12g + 24, q.beat + 12],
    "Clean Pareto frontier step chart with blueprint diagonal hatching showing EUQ-4 and EUQ-12G dominating NVFP4.");
}

// =========================================================================
// SCENE 4 — REAL HARDWARE SPEED (RTX 3090 Inkling-2-Mini + Unmodified vLLM)
// =========================================================================
function scene4(s) {
  const { q } = s;
  const mouse = [
    track([0, 0], [q.gb18 - 6, 0], [q.tok108 + 20, 1]),
    track([0, 0], [q.tok182 - 8, 0], [q.tok213 + 22, 1]),
    track([0, 0], [q.vram12 - 6, 0], [q.vram12 + 26, 1]),
    track([0, 0], [q.vllm - 6, 0], [q.fast25 + 16, 1]),
  ];
  const body = [
    topBar("1× RTX 3090  ·  Real Weights", "Inkling-2-Mini (~55B)  ·  Unmodified vLLM 0.15", q.open),

    // Hero speed numbers on left
    group([
      type(96, 294, 108, D.inkEuqSpec, { color: COBALT }),
      type(96, 376, 32, "tok/s speculative  (1.69×)", { face: "semi", color: INK }),
      type(96, 444, 48, D.inkEuqPlain + " tok/s plain", { face: "bold", color: SLATE }),
      mono(96, 498, "vs 108.2 / 126.2 tok/s SQ-20", { size: 22, color: SLATE }),
      mono(96, 558, "32/32 Python Top-1  ·  6/6 tests pass", { size: 23, color: COBALT, from: q.py - 4 }),
    ], q.tok182 - 10),

    // Isometric speed bar labels (floating cleanly above the rolling spheres!)
    rtype(732, 384, 26, "SQ-20", { face: "semi", color: SLATE, from: q.gb18 - 4 }),
    rtype(732, 492, 28, "EUQ-TURBO", { face: "bold", color: COBALT, from: q.tok182 - 6 }),
    mid(1224, 194, 30, "108.2 → 126.2 tok/s", { face: "semi", color: SLATE, from: q.tok108 + 6 }),
    mid(1624, 158, 34, "181.9 → 212.8 tok/s", { face: "bold", color: COBALT, from: q.tok213 + 6 }),

    // VRAM card labels (aligned with shader card at y = 685, rx0=965..1765, 12GB at x=1365)
    group([
      mono(782, 658, "SQ-20 VRAM", { size: 22, color: SLATE }),
      mono(782, 712, "EUQ-TURBO", { size: 22, color: COBALT }),
      mono(1365, 622, "12 GB line", { size: 22, color: COBALT_DARK, align: "center" }),
      mono(1640, 658, "19.35 GiB", { size: 22, color: SLATE }),
      type(1408, 712, 25, "11.84 GiB  (< 12 GB)", { face: "bold", color: COBALT }),
    ], q.vram12 - 2),

    // Unmodified vLLM 0.15 receipt card (aligned with shader card at y = 892)
    group([
      type(790, 868, 28, "Unmodified vLLM 0.15.0  ·  EUQ-NVFP4 Drop-In", { face: "bold", color: COBALT }),
      mono(790, 922, "0 warnings  ·  3.31× smaller  ·  4.31× load  ·  2.47× serving", { size: 23, color: INK }),
    ], q.vllm - 4),

    caption("1.69× faster.", "Fits under 12 GB.", q.open),
  ];
  return take(s, "s04_speed", mouse, body, [q.tok182 + 24, q.vram12 + 28, q.fast25 + 10],
    "Isometric speed race (108 -> 182 -> 213 tok/s), 12 GB VRAM clearance ruler, and unmodified vLLM 0.15 strip.");
}

// =========================================================================
// SCENE 5 — OPTIMIZATIONS 1 & 2 (Isometric Layer Stack + FP8 Scale Caliper)
// =========================================================================
function scene5(s) {
  const { q } = s;
  const mouse = [
    track([0, 0], [q.first - 6, 0], [q.spike + 14, 1]),
    track([0, 0], [q.fold - 6, 0], [q.zero + 18, 1]),
    track([0, 0], [q.second - 4, 0], [q.ticks + 16, 1]),
    track([0, 0], [q.ticks - 2, 0], [q.lock + 14, 1]),
  ];
  const body = [
    topBar("Optimizations 1 & 2  ·  Zero Runtime Cost", "SmoothQuant RMSNorm Folding  ·  FP8 UE4M3FN Search", q.open),

    // Outlier channel bar readout (left-top above channel bars at y=490)
    group([
      type(125, 226, 78, "44.6×", { color: ALERT, until: q.norms }),
      type(125, 226, 68, "59 RMSNorms", { color: COBALT, from: q.norms }),
      mono(125, 294, "Input channel spike (Gemma-4)", { size: 22, color: SLATE, until: q.norms }),
      mono(125, 294, "Folded upstream  ·  0 extra inference ops", { size: 22, color: COBALT, from: q.norms }),
    ], q.spike - 6),

    mono(1335, 148, "Gemma-4 Transformer Stack  ·  59 folded RMSNorm groups", {
      size: 22, color: SLATE, align: "center", from: q.first,
    }),

    // FP8 UE4M3FN Caliper card labels (aligned with shader card at x=760..1815, y=838)
    group([
      type(790, 742, 28, "2. FP8 UE4M3FN Scale-Tick Search", { face: "bold", color: INK }),
      mono(1785, 742, "Same 4.50-bit wire", { size: 22, color: COBALT, align: "right" }),
      mono(1034, 932, "amax/6", { size: 22, color: SLATE, align: "center" }),
      mono(1200, 932, "4/6", { size: 22, color: SLATE, align: "center" }),
      type(1400, 932, 24, "EUQ min-error tick", { face: "bold", color: COBALT, align: "center", from: q.ticks }),
    ], q.second - 2),

    caption("Fold 44.6× spikes.", "Search FP8 ticks.", q.open),
  ];
  return take(s, "s05_opt_fold", mouse, body, [q.spike + 14, q.norms + 18, q.lock + 8],
    "Isometric Gemma-4 layer stack pops cobalt RMSNorms folding 44.6x spikes, then FP8 caliper locks onto min error.");
}

// =========================================================================
// SCENE 6 — OPTIMIZATIONS 3 & 4 (3D Wireframe Heightfield + Silicon Split)
// =========================================================================
function scene6(s) {
  const { q } = s;
  const mouse = [
    track([0, 0], [q.open + 4, 0], [q.fwht + 18, 1]),
    track([0, 0], [q.spreads - 4, 0], [q.cd + 24, 1]),
    track([0, 0], [q.fourth - 4, 0], [q.cuda + 20, 1]),
    track([0, 0], [q.cliff + 4, 0], [q.pct11 + 16, 1]),
  ];
  const body = [
    topBar("Optimizations 3 & 4  ·  Rotation & Hardware Planner", "Block-FWHT (H² = B·I)  ·  CUDA vs Apple M3 Ultra", q.open),

    // Left hero readout for Hadamard + CD
    group([
      type(96, 282, 98, "+19 dB", { color: COBALT }),
      type(96, 358, 30, "Heavy-tailed outlier SQNR", { face: "semi", color: INK }),
      mono(96, 408, "Walsh-Hadamard + 2-sweep weighted CD", { size: 22, color: SLATE }),
      mono(96, 452, "25.28 dB held-out on Gemma-4", { size: 22, color: COBALT }),
    ], q.cd - 8),

    mono(1290, 114, "3D Weight Surface  ·  H² = B·I  (exact dot-product invariance)", {
      size: 22, color: SLATE, align: "center", from: q.fwht,
    }),

    // Silicon Planner Split Cards (aligned with c1 at (1020, 810), c2 at (1555, 810))
    group([
      type(802, 712, 30, "NVIDIA CUDA", { face: "bold", color: INK }),
      mono(802, 756, "3-bit MoE  ·  prmt.b32 + dp4a", { size: 22, color: SLATE }),
      mono(802, 800, "181.9 tok/s 3090  ·  1,452 GB/s B200", { size: 22, color: COBALT }),
    ], q.cuda - 6),
    group([
      type(1338, 712, 30, "Apple M3 Ultra", { face: "bold", color: INK }),
      mono(1338, 756, "Sub-4-bit hits AGX ALU cliff", { size: 22, color: ALERT, until: q.m3u }),
      mono(1338, 756, "Planner selects all-4-bit EUQ-4", { size: 22, color: COBALT, from: q.m3u }),
      mono(1338, 800, "+11.3% faster vs 3-bit  ·  751 GB/s", { size: 22, color: COBALT, from: q.pct11 - 4 }),
    ], q.apple - 6),

    caption("Rotate outliers.", "Match the silicon.", q.open),
  ];
  return take(s, "s06_opt_rotate", mouse, body, [q.fwht + 12, q.db19 + 14, q.pct11 + 12],
    "3D wireframe heightfield smooths sharp vermilion spikes under Hadamard H^2=B*I, then CUDA vs Apple M3 Ultra split.");
}

// =========================================================================
// SCENE 7 — VERIFICATION & 81 STANDALONE LEAN 4 THEOREMS (9x9 Wafer!)
// =========================================================================
function scene7(s) {
  const { q } = s;
  const mouse = [
    track([0, 0], [q.open + 4, 0], [q.disjoint + 18, 1]),
    track([0, 0], [q.lean81 - 6, 0], [q.sec65 + 12, 1]),
    track([0, 0], [q.zero - 4, 0], [q.sec65 + 16, 1]),
    track([0, 0], [q.disjoint - 4, 0], [q.verify + 18, 1]),
  ];
  const body = [
    topBar("Verification & Formal Proofs", "Lean v4.37.1  ·  0 Mathlib  ·  0 sorry", q.open),

    // Left hero verification readout
    group([
      type(96, 294, 108, "81 / 81", { color: COBALT }),
      type(96, 376, 32, "Lean 4 theorems proved in 6.5 s", { face: "semi", color: INK }),
      mono(96, 430, "23 Hadamard  ·  48 QuantBit  ·  10 Cartridge", { size: 22, color: SLATE }),
      mono(96, 474, "K8V4 KV strides  ·  4× StepMix  ·  0 sorry", { size: 22, color: COBALT }),
    ], q.lean81 - 6),

    group([
      mono(96, 566, "Next on roadmap:", { size: 22, color: FAINT }),
      mono(96, 604, "AWQ · GPTQ · ModelOpt · GGUF · Blackwell W4A4", { size: 22, color: SLATE }),
    ], q.next - 4),

    // 4-item verification strip inside bottom-right card (x=805..1815, y=868)
    group([
      type(840, 848, 25, "Disjoint Splits", { face: "bold", color: INK }),
      mono(840, 896, "train / val / test", { size: 22, color: SLATE }),

      type(1105, 848, 25, "6/6 Python", { face: "bold", color: INK, from: q.py - 4 }),
      mono(1105, 896, "subprocess exec", { size: 22, color: SLATE, from: q.py - 4 }),

      type(1355, 848, 25, "Disk --verify", { face: "bold", color: COBALT, from: q.verify - 4 }),
      mono(1355, 896, "1e-7 · O(1) RAM", { size: 22, color: SLATE, from: q.verify - 4 }),

      type(1605, 848, 25, "Lean 4.37", { face: "bold", color: COBALT, from: q.lean81 - 4 }),
      mono(1605, 896, "81/81 · 0 sorry", { size: 22, color: SLATE, from: q.lean81 - 4 }),
    ], q.disjoint - 2),

    caption("Verified on disk.", "Proved in Lean 4.", q.open),
  ];
  return take(s, "s07_verify", mouse, body, [q.verify + 12, q.lean81 + 35, q.next + 12],
    "Isometric 9x9 dotted proof wafer illuminates all 81 Lean 4 theorems with reticle lock + 4-item audit strip.");
}

// =========================================================================
// SCENE 8 — HOW TO RUN IT + SWISS CLOSING CARD (Thinkingless 0:24-0:27!)
// =========================================================================
function scene8(s) {
  const { q, duration } = s;
  const mouse = [
    track([0, 0], [q.open + 16, 1]),
    track([0, 0], [q.build - 6, 0], [q.two + 14, 1]),
    track([0, 0], [q.open + 12, 0], [q.lean + 20, 1]),
    track([0, 0], [duration - 1, 1]),
  ];
  const body = [
    topBar("Open Source  ·  CUDA · Metal · Vulkan · WebGPU", "EUQ v2.1  ·  Colab Notebook Included", q.open),

    type(112, 370, 112, "Eureka Quant", { face: "bold", color: INK, from: q.open }),
    type(112, 464, 40, "Smaller. Faster. Cleaner.", { face: "book", color: COBALT, from: q.open + 8 }),

    // Clean 2-command terminal box (aligned with shader card at x=113..1137, y=692)
    group([
      mono(144, 608, "# 1. Build C11 library + verify all 81 Lean 4 proofs", { size: 22, color: FAINT }),
      mono(144, 654, "make OUT=/tmp/euq lib-imix test-lean", { size: 27, color: INK }),
      mono(144, 724, "# 2. Convert & disk-verify a drop-in vLLM checkpoint", { size: 22, color: FAINT }),
      mono(144, 770, "python3 tools/euq_convert.py --format nvfp4-stock --verify", { size: 24, color: COBALT }),
    ], q.build - 8),

    mono(112, 916, "github.com/phenomenon0/eureka-quant   ·   mostlyquantized.com", {
      size: 25, color: SLATE, from: q.links - 8,
    }),

    mid(1525, 838, 24, "EUQ v2.1  ·  81 / 81 PROVED", { face: "mono", color: COBALT, from: q.lean }),
  ];
  return take(s, "s08_run", mouse, body, [q.kernels + 10, q.two + 10, duration - 4],
    "Classic Swiss closing sheet with cobalt rail + resting marble, 2-command card, and geometric verification lattice.");
}

export default function buildFilm() {
  const scenes = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8];
  // Omit dark cinematic grade so bright architectural drafting paper stays pure, crisp sRGB white!
  return (
    <Film width={width} height={height} fps={fps} fonts={fonts} audioMap={soundtrack()}>
      {scenes.map((fn, i) => fn(shots[i]))}
    </Film>
  );
}
