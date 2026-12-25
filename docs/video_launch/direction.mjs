// Word-locked timing, verified EUQ v2.1 receipts, and audio map for Eureka Quant Launch Film.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const dir = fileURLToPath(new URL(".", import.meta.url));
export const audioDir = path.resolve(process.env.EUQ_VIDEO_AUDIO_DIR || "/tmp/eureka-quant-launch/audio");
const read = file => fs.readFileSync(path.resolve(dir, file), "utf8");
const json = file => JSON.parse(read(file));
export const wgsl = name => read("shaders/" + name + ".wgsl");

const cast = json("cast_script.json");
const tracks = json(path.join(audioDir, "voice_tracks.json"));
const timeline = json(path.join(audioDir, "timeline.json"));
export const { fps, width, height, totalFrames } = timeline;
assert.deepEqual([width, height, fps, tracks.length, timeline.scenes.length], [1920, 1080, 30, 8, 8]);

// Verbatim contiguous Whisper token anchors (sync points ONLY; no transcript strings shown on screen).
const direction = {
  s01_intro: {
    open: "Nobody", fp16: "FP16", q4: "Q4,", sub4: "Lossy", nvfp4: "Nvidia's",
    why: "So why", eureka: "Eureka Quant?", pushed: "pushed", smaller: "smaller",
  },
  s02_fidelity: {
    open: "Take", gemma: "Gemma", bits: "4 .5 bits", euq: "Eureka NVFP4",
    kl: "0 .090", rtn: "0 .192", four6: "0 .188", half: "half the",
    prose: "Pro's", top1: "97 .5", sqnr: "signal to noise", db: "3 .2 decibels",
  },
  s03_pareto: {
    open: "Now", euq4: "Ureka 4", fewer: "fewer bits", kl56: "KL56", kl083: "0 .083",
    ent: "0 .813.", step: "Step down", euq12g: "12G", shrink: "11GB,",
    save: "3 .4GB", beat: "beating 4 over 6",
  },
  s04_speed: {
    open: "Fewer", gpu: "RTX 3090", inkling: "inkling", turbo: "Eureka Turbo",
    gb18: "18 gigabytes", gb109: "10 .9,", vram12: "12 gigabyte",
    tok108: "108", tok182: "182", tok213: "213", py: "Python unit",
    vllm: "VLLM", warn0: "zero warnings,", fast25: "2 .5 times",
  },
  s05_opt_fold: {
    open: "Here", first: "First,", spike: "44 .6", fold: "fold",
    norms: "59 upstream", zero: "0 extra", second: "Second,",
    six: "divide by 6", ticks: "FP8 scale ticks", lock: "minimum error.",
  },
  s06_opt_rotate: {
    open: "Third,", fwht: "Walsh Hadamard", spreads: "spreads",
    cd: "coordinate descent,", db19: "19 decibels",
    fourth: "Fourth,", cuda: "Cuda rips", apple: "Apple M3 Ultra",
    cliff: "ALU cliff", m3u: "all four -bit", pct11: "11 %",
  },
  s07_verify: {
    open: "How", disjoint: "disjoint", py: "Python unit",
    verify: "verify reloads", err: "1e minus 7.",
    lean81: "81 standalone", zero: "0 sorry", sec65: "6 .5 seconds.",
    next: "AWQ",
  },
  s08_run: {
    open: "Everything", kernels: "CUDA,", colab: "colab",
    lean: "81 lean", build: "Build,", two: "two commands.", links: "Links",
  },
};

const frame = sec => Math.ceil(sec * fps - 1e-7);
const overlaps = [0, 14, 14, 14, 14, 14, 14, 16];

export const shots = timeline.scenes.map((s, i) => {
  const track = tracks[i];
  assert.equal(s.id, Object.keys(direction)[i]);
  assert.equal(s.id, cast.lines[i].id);
  assert(fs.existsSync(track.wav), "Missing narration WAV: " + track.wav);
  const start = i ? frame(s.startSec) - overlaps[i] : 0;
  const end = i === timeline.scenes.length - 1 ? totalFrames : frame(timeline.scenes[i + 1].startSec);
  const fadeOut = i === timeline.scenes.length - 1 ? null : end - start - overlaps[i + 1];
  const q = {}, log = {};
  for (const [name, phrase] of Object.entries(direction[s.id])) {
    const tokens = phrase.split(" ");
    const matches = s.words.flatMap((_, n) =>
      tokens.every((w, k) => s.words[n + k]?.w === w) ? [n] : []);
    assert.equal(matches.length, 1, `${s.id} cue ${name} / "${phrase}" matched ${matches.length}`);
    const index = matches[0], w = s.words[index];
    const sec = Number((s.startSec + w.t).toFixed(4));
    const global = frame(sec);
    q[name] = global - start;
    log[name] = { phrase, index, t: w.t, sec, global, local: q[name] };
  }
  return {
    id: s.id, title: s.title, narration: s.spokenText, index: i, q, log,
    start, end, duration: end - start, overlap: overlaps[i], fadeOut,
  };
});

// Bright, rhythmic architectural pulse (104 BPM, A2 root 110 Hz) + crisp word-locked Foley.
export function soundtrack() {
  const root = 110.0;
  const sfx = [];
  const emit = (sceneIdx, name, kind, gain, pan = 0) => {
    sfx.push({ time_sec: shots[sceneIdx].log[name].sec, kind, gain, pan });
  };
  const chime = (i, name, ratio, pan = 0, gain = 0.34) =>
    emit(i, name, { type: "chime", freq_hz: root * ratio, dur_s: 0.9 }, gain, pan);
  const click = (i, name, clicks = 2, pan = 0) =>
    emit(i, name, { type: "mechanical_ratchet", clicks, rate_hz: 15, pitch_hz: root * 12 }, 0.22, pan);
  const data = (i, name, pitch_mul = 1.0, pan = 0) =>
    emit(i, name, { type: "bit_cascade", pitch_mul }, 0.22, pan);
  const stamp = (i, name, pan = 0) =>
    emit(i, name, { type: "stamp_thud" }, 0.28, pan);

  // Scene 1
  click(0, "q4", 1, -0.2); click(0, "nvfp4", 2, 0.2); chime(0, "eureka", 6, 0, 0.38);
  // Scene 2
  click(1, "rtn", 1, 0.2); click(1, "four6", 1, 0.2); chime(1, "kl", 6, 0.1);
  stamp(1, "half", 0); chime(1, "top1", 8, 0.2); chime(1, "db", 10, 0.3);
  // Scene 3
  chime(2, "kl083", 8, 0.15); click(2, "step", 2, -0.1); chime(2, "save", 10, 0.2);
  // Scene 4
  click(3, "gb109", 2, 0.1); chime(3, "tok182", 6, 0.15); chime(3, "tok213", 9, 0.25);
  stamp(3, "warn0", 0.2);
  // Scene 5
  click(4, "spike", 3, -0.25); chime(4, "norms", 6, 0.15); click(4, "ticks", 3, 0.25); chime(4, "lock", 8, 0.25);
  // Scene 6
  data(5, "fwht", 1.1, 0.15); chime(5, "db19", 8, -0.2); click(5, "cuda", 2, -0.2); chime(5, "pct11", 10, 0.25);
  // Scene 7
  click(6, "disjoint", 2, 0.1); data(6, "verify", 1.15, 0.15); data(6, "lean81", 1.35, 0.2); stamp(6, "zero", 0);
  // Scene 8
  chime(7, "open", 6, 0); click(7, "two", 2, -0.15); chime(7, "links", 8, 0, 0.30);

  return {
    sample_rate: 48000,
    duration_sec: totalFrames / fps,
    voice_tracks: tracks,
    voice_gain: 1.0,
    bed_gain: 0.13,
    sfx_gain: 0.22,
    duck_floor: 0.22,
    duck_strength: 8.0,
    reverb_mix: 0.08,
    auto_transition_sfx: false,
    procedural_score: {
      mood: "minimal_pulse",
      bpm: 104,
      root_hz: root,
      gain: 0.085,
      duck_weight: 0.94,
      accent_times_sec: shots.map(s => s.log.open.sec),
    },
    sfx: sfx.sort((a, b) => a.time_sec - b.time_sec),
  };
}

// Single source of verified EUQ v2.1 receipts (commit e42794c).
export const D = {
  gemmaRawGiB: "48.07",
  gemmaKlRtn: "0.192",
  gemmaKl46: "0.188",
  gemmaKlStock: "0.090",
  gemmaKlEuq4: "0.083",
  gemmaKl12g: "0.184",
  gemmaTop1Prose: "97.5%",
  gemmaSqnrGain: "+3.24 dB",
  gemmaSqnrStock: "24.29",
  gemmaSqnr46: "21.05",
  gemmaSqnrRtn: "20.59",
  gemmaEntEuq4: "0.813",
  gemmaEntBf16: "0.815",
  gemmaSaveGiB: "3.37 GiB",
  inkSqSize: "18.02 GiB",
  inkEuqSize: "10.86 GiB",
  inkEuqVram: "11.84 GiB",
  inkSqPlain: "108.2",
  inkSqSpec: "126.2",
  inkEuqPlain: "181.9",
  inkEuqSpec: "212.8",
  leanCount: "81",
  leanTime: "6.5 s",
};
