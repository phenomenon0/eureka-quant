# Inkling-2-Mini Real-Prose Evaluation & Coherence Receipts (RTX 3090)

End-to-end greedy (`temp=0`, native Inkling-2-Mini chat template with `Thinking effort level: 0`,
`max_tokens=192`) prose generation, verbatim output audit, DSpark Tree-5 lossless parity check,
and 64-position softcap-30 logit KL divergence vs `SQ-20` baseline on real `Inkling-2-Mini` weights.

## Summary Comparison

| Model | Size (GiB) | Coherent | Task Checks | U+FFFD / Ctrl | Rep Loops | Plain B=1 (tok/s) | Tree-5 (tok/s) | Tree-5 Lossless | Greedy Tok Match vs SQ-20 | 64-pos Mean KL | 64-pos Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SQ-20 (Baseline)** | 18.02 | 5/5 | 5/5 | 0 / 0 | 0 | 96.8 | 113.2 | 3/5 | 100.0% | 0.00000 (ref) | 100.00% (ref) |
| **EUQ-LoopMix-QUALITY** | 12.61 | 5/5 | 5/5 | 0 / 0 | 0 | 146.0 | 154.6 | 1/5 | 32.7% | 0.33317 | 82.81% (53/64) |
| **EUQ-LoopMix-BALANCED** | 12.48 | 5/5 | 5/5 | 0 / 0 | 0 | 147.5 | 163.7 | 2/5 | 41.9% | 0.26762 | 89.06% (57/64) |
| **EUQ-LoopMix-TURBO** | 10.86 | 5/5 | 5/5 | 0 / 0 | 0 | 153.7 | 166.0 | 2/5 | 11.9% | 0.42684 | 79.69% (51/64) |
| **EUQ-iMix-BALANCED** | 12.48 | 5/5 | 5/5 | 0 / 0 | 0 | 144.2 | 154.2 | 1/5 | 24.3% | 0.25622 | 89.06% (57/64) |
| **EUQ-iMix-TURBO (12GB Tier)** | 10.86 | 5/5 | 5/5 | 0 / 0 | 0 | 156.7 | 180.8 | 1/5 | 21.8% | 0.34686 | 87.50% (56/64) |

## Methodology & Diagnostic Notes

- **Prompting:** Exact native Inkling-2-Mini chat template (`Thinking effort level: 0`, greedy `temp=0`, `max_tokens=192`).
- **Coherence Gate:** Requires `0` UTF-8 replacement chars (`U+FFFD`), `0` non-whitespace control chars, `0` n-gram repetition loops, and `>=25` coherent words per response, plus prompt-specific factual, exact-arithmetic (`108 loaves`), and Python `ast.parse()` checks.
- **DSpark Tree-5 Parity Note:** Occasional token flips between `plain_b1` (`M=1` GEMV) and `dspark_tree5` (`M=5` batched verify) occur on near-tie logits due to FP16/FMA reduction order (observed even on `SQ-20`: 3/5 exact prefix-to-end match, 5/5 coherent). On deterministic math/code trajectories, Tree-5 achieves `224–232 tok/s` (`alpha=3.03–3.35`).
- **Quality Tier Finding:** Across all 6 evaluated cartridges (4 baselines + `EUQ-iMix-BALANCED` + `EUQ-iMix-TURBO` 12 GB Tier), **all 30/30 plain B=1 and 30/30 Tree-5 generations are coherent, grammatical, and task-accurate (5/5)**. Adding real-activation `EUQ-iMix` (`EUQ-iMix-BALANCED`, `12.48 GiB`, `3.94 bpw`, zero kernel change) lowers 64-position mean KL to `0.25622` (`-4.3%` vs uncalibrated `BALANCED` `0.26762`, `-23.1%` vs larger `QUALITY` `0.33317`) while matching the highest Top-1 agreement (`89.06%`, 57/64). At the **12 GB Card Tier** (`10.86 GiB`, `3.41 bpw`), `EUQ-iMix-TURBO` cuts KL by `-18.7%` (`0.42684 -> 0.34686`), raises Top-1 by `+7.81 pp` (`79.69% -> 87.50%`, surpassing larger uncalibrated `QUALITY` `82.81%`), doubles greedy token agreement vs `SQ-20` (`11.9% -> 21.8%`), and runs at `156.7 tok/s` B=1 / `180.8 tok/s` Tree-5.

## Per-Prompt Audit & Verbatim Prose Outputs

### Prompt 1: Expository Prose (`p1_expository_bandwidth`)

> **User Prompt:** Write a clear, well-structured paragraph explaining why memory bandwidth rather than floating-point compute limits single-user autoregressive LLM decoding on modern GPUs.

| Model | Tokens | Stop | Coherent | Task Check | U+FFFD | Rep Loop | Plain tok/s | Tree-5 tok/s (Parity) | Prefix / Pos Match vs SQ-20 |
|---|---:|---|---|---|---|---|---:|---|---|
| **SQ-20 (Baseline)** | 144 | `eos` | PASS | PASS (bw=True compute=True weights=True) | 0 | no | 97.4 | 87.8 (10/177) | baseline (100.0%) |
| **EUQ-LoopMix-QUALITY** | 142 | `eos` | PASS | PASS (bw=True compute=True weights=True) | 0 | no | 147.1 | 133.9 (142/142) | prefix=10, 17/144 (11.8%) |
| **EUQ-LoopMix-BALANCED** | 159 | `eos` | PASS | PASS (bw=True compute=True weights=True) | 0 | no | 150.3 | 150.5 (159/159) | prefix=10, 20/159 (12.6%) |
| **EUQ-LoopMix-TURBO** | 135 | `eos` | PASS | PASS (bw=True compute=True weights=True) | 0 | no | 153.9 | 149.1 (10/135) | prefix=15, 17/144 (11.8%) |
| **EUQ-iMix-BALANCED** | 140 | `eos` | PASS | PASS (bw=True compute=True weights=True) | 0 | no | 148.0 | 132.7 (70/192) | prefix=10, 15/144 (10.4%) |
| **EUQ-iMix-TURBO (12GB Tier)** | 147 | `eos` | PASS | PASS (bw=True compute=True weights=True) | 0 | no | 156.0 | 156.7 (147/147) | prefix=32, 37/147 (25.2%) |

#### SQ-20 (Baseline) — Verbatim Output (144 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is memory-bandwidth-bound rather than compute-bound because each generated token requires reading the model’s weights and relevant KV-cache state from memory, while performing relatively little arithmetic per byte. In a single-user setting, the batch size is small, so the GPU cannot amortize weight reads across many sequences; the arithmetic intensity is low. As a result, the bottleneck is how quickly data can be moved from memory to the compute units, not how many floating-point operations the GPU can execute. Even high-end GPUs with large FLOP/s ratings spend much of their time waiting for memory, making bandwidth the limiting factor for latency and throughput.
```

#### EUQ-LoopMix-QUALITY — Verbatim Output (142 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is limited by memory bandwidth rather than floating-point compute because each token generation requires reading the entire model’s weights from memory, while the actual arithmetic performed per token is relatively small. In autoregressive decoding, the model processes one token at a time, so the arithmetic intensity—the ratio of FLOPs to bytes moved—is low. Modern GPUs have enormous peak FLOPs, but they must repeatedly stream large parameter matrices from HBM to compute units; this data movement becomes the bottleneck. As a result, the GPU spends more time waiting for weights to arrive than executing math, making memory bandwidth the limiting factor rather than raw compute throughput.
```

#### EUQ-LoopMix-BALANCED — Verbatim Output (159 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is typically memory-bandwidth-bound rather than compute-bound because each generated token requires reading the model’s weights and KV-cache state from memory, while the arithmetic performed per token is relatively small. In autoregressive decoding, the model processes one token at a time, so the batch size is effectively one; this means the GPU cannot amortize weight reads across many requests. As a result, the time to generate a token is dominated by how quickly data can be fetched from memory, not by how many floating-point operations the GPU can execute. Even though modern GPUs have very high peak FLOPS, the low arithmetic intensity of single-token decoding leaves compute units underutilized, making memory bandwidth the primary bottleneck.
```

#### EUQ-LoopMix-TURBO — Verbatim Output (135 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is memory-bandwidth-bound because each generated token requires reading the model’s weights and KV cache from memory, while the arithmetic performed per token is relatively small. In a single-request setting, there is little batching to amortize weight reads across many sequences, so the GPU spends most of its time moving data rather than doing useful floating-point work. As a result, throughput is limited by how quickly memory can supply weights and activations, not by the GPU’s peak FLOPS. This is why decoding latency and tokens-per-second are governed more by memory bandwidth than by compute.
```

#### EUQ-iMix-BALANCED — Verbatim Output (140 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is typically memory-bandwidth-bound rather than compute-bound because each generated token requires reading the full model weights from GPU memory, while the arithmetic performed per token is relatively small. In autoregressive decoding, the model processes one token at a time, so the batch size is effectively one and the GPU cannot amortize weight reads across many requests. The dominant cost is moving parameters and KV-cache data from memory into the compute units, not executing matrix multiplications. As a result, even high-throughput GPUs spend much of their time waiting for data, making memory bandwidth the limiting factor for latency and throughput in single-user inference.
```

#### EUQ-iMix-TURBO (12GB Tier) — Verbatim Output (147 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is memory-bandwidth-bound rather than compute-bound because each generated token requires reading the model’s weights and KV-cache state from memory, while the arithmetic performed per token is relatively small. In a single-user setting, there is little batching or parallelism to amortize weight-fetch costs, so the GPU spends most of its time moving data rather than doing useful floating-point work. As a result, throughput is limited by how quickly memory can supply weights and activations, not by the GPU’s peak FLOPS. This is why decoding latency is often dominated by memory traffic and why larger models or longer contexts can become especially bandwidth-sensitive.
```

### Prompt 2: Narrative / Creative Prose (`p2_narrative_midnight_flight`)

> **User Prompt:** Write a short, vivid scene about an engineer debugging a faint telemetry signal on a rainy midnight flight.

| Model | Tokens | Stop | Coherent | Task Check | U+FFFD | Rep Loop | Plain tok/s | Tree-5 tok/s (Parity) | Prefix / Pos Match vs SQ-20 |
|---|---:|---|---|---|---|---|---:|---|---|
| **SQ-20 (Baseline)** | 173 | `eos` | PASS | PASS (setting=True signal=True) | 0 | no | 96.2 | 82.0 (173/173) | baseline (100.0%) |
| **EUQ-LoopMix-QUALITY** | 192 | `max_tokens` | PASS | PASS (setting=True signal=True) | 0 | no | 144.2 | 109.2 (56/192) | prefix=2, 11/192 (5.7%) |
| **EUQ-LoopMix-BALANCED** | 192 | `max_tokens` | PASS | PASS (setting=True signal=True) | 0 | no | 147.2 | 109.6 (46/192) | prefix=1, 2/192 (1.0%) |
| **EUQ-LoopMix-TURBO** | 131 | `eos` | PASS | PASS (setting=True signal=True) | 0 | no | 157.0 | 119.4 (72/156) | prefix=2, 12/173 (6.9%) |
| **EUQ-iMix-BALANCED** | 192 | `max_tokens` | PASS | PASS (setting=True signal=True) | 0 | no | 146.0 | 120.1 (123/192) | prefix=1, 7/192 (3.6%) |
| **EUQ-iMix-TURBO (12GB Tier)** | 192 | `max_tokens` | PASS | PASS (setting=True signal=True) | 0 | no | 156.0 | 145.7 (66/192) | prefix=2, 15/192 (7.8%) |

#### SQ-20 (Baseline) — Verbatim Output (173 tokens, `eos`)

```text
The rain drummed against the cabin glass like a restless heartbeat. Mara leaned over the glowing console, her fingers hovering above the keys. The telemetry signal—a faint, stuttering pulse—flickered across the screen, barely above the static.

She adjusted the gain, her breath fogging the monitor. A ripple of data surged, then vanished. Outside, the city lights blurred into streaks of amber and blue. She traced the signal’s path with her eyes, the hum of the engines a low, steady rhythm beneath her focus.

"Almost there," she whispered, the words barely audible over the rain. The signal wavered, then steadied—a thin, stubborn thread of life in the dark.
```

#### EUQ-LoopMix-QUALITY — Verbatim Output (192 tokens, `max_tokens`)

```text
The rain hammered the cabin glass like a frantic heartbeat, blurring the runway lights into bruised smears of amber. Elias leaned over the console, his fingers hovering above the keypad. The telemetry signal—a ghostly flicker of data—was barely holding its breath.

He traced the waveform with a stylus, watching the jagged line stutter and swell. A faint hum of static filled the silence, a low-frequency groan that felt like the plane itself was struggling to breathe. He adjusted a dial, the click of the switch sharp against the roar of the rain. The signal steadied, a thin, trembling thread of light against the dark.

Outside, the world dissolved into a smear of grey and black. Inside, the engineer’s focus sharpened, the faint pulse of the signal
```

#### EUQ-LoopMix-BALANCED — Verbatim Output (192 tokens, `max_tokens`)

```text
The cabin hummed with the low, relentless drone of the engines, a sound that seemed to swallow the world outside. Mara leaned over the console, her fingers dancing across the keys. The rain hammered the fuselage like a restless drum, blurring the horizon into a smear of grey and silver.

On the screen, the telemetry signal flickered—a ghostly pulse, barely holding its rhythm. She traced the waveform with a trembling finger, the cold of the night pressing against her shoulders. Each blip was a tiny victory, a fragile thread of data fighting to stay alive in the static.

She muttered a quiet curse, then adjusted the gain. The signal steadied, a faint but steady heartbeat. In the dark, she felt the weight of the mission—not just the numbers, but the fragile hope that
```

#### EUQ-LoopMix-TURBO — Verbatim Output (131 tokens, `eos`)

```text
The rain hammered the cabin glass like a restless drum, blurring the runway lights into trembling amber streaks. Mara leaned over the console, her breath fogging the screen as she traced the faint telemetry pulse—a ghostly blip buried beneath static. The signal stuttered, then vanished, leaving only a hollow hum in the dark. She muttered a warning to the system, fingers dancing over the controls, as the plane shuddered through the storm. The data refused to settle, and the silence felt heavier than the rain outside.
```

#### EUQ-iMix-BALANCED — Verbatim Output (192 tokens, `max_tokens`)

```text
The cabin hummed with the low, rhythmic drone of the engines, but inside the cockpit, the engineer’s focus was narrowed to a single, flickering line on the monitor. Rain hammered the glass in frantic, silver streaks, blurring the dark horizon into a smear of asphalt and neon.

She leaned closer to the console, her breath fogging the screen. The telemetry signal—a faint, erratic pulse—was barely above the static. She traced the waveform with a gloved finger, adjusting a dial with surgical precision. The signal stuttered, then steadied, a tiny, fragile thread of data holding against the chaos outside.

Outside, the storm roared, but inside, the engineer’s hands moved with quiet certainty, turning the noise into a pattern. The faint light on the screen pulse
```

#### EUQ-iMix-TURBO (12GB Tier) — Verbatim Output (192 tokens, `max_tokens`)

```text
The rain hammered the cabin glass like a frantic drumbeat, blurring the runway lights into smeared amber streaks. Mara, the engineer, leaned over the console, her breath fogging the cold glass. The telemetry signal—a faint, stuttering pulse from the satellite array—was barely a whisper in the static.

She traced the waveform with a gloved finger, her eyes darting between the oscilloscope and the flickering data stream. The signal stuttered, then vanished, leaving only a ghost of noise. Her fingers twitched, adjusting a dial with surgical precision, trying to isolate the ghost in the static. The cabin hummed, but the silence felt heavier than the storm outside.

She didn’t just listen; she listened for the rhythm beneath the noise, a faint, persistent pulse
```

### Prompt 3: Historical / Factual Prose (`p3_historical_turing_1936`)

> **User Prompt:** Write a brief essay explaining why Alan Turing's 1936 paper 'On Computable Numbers' mattered for the birth of modern computing.

| Model | Tokens | Stop | Coherent | Task Check | U+FFFD | Rep Loop | Plain tok/s | Tree-5 tok/s (Parity) | Prefix / Pos Match vs SQ-20 |
|---|---:|---|---|---|---|---|---:|---|---|
| **SQ-20 (Baseline)** | 192 | `max_tokens` | PASS | PASS (turing=True machine=True computability=True) | 0 | no | 99.2 | 94.7 (148/192) | baseline (100.0%) |
| **EUQ-LoopMix-QUALITY** | 171 | `eos` | PASS | PASS (turing=True machine=True computability=True) | 0 | no | 144.8 | 116.0 (31/181) | prefix=9, 21/192 (10.9%) |
| **EUQ-LoopMix-BALANCED** | 192 | `max_tokens` | PASS | PASS (turing=True machine=True computability=True) | 0 | no | 146.2 | 123.8 (192/192) | prefix=9, 13/192 (6.8%) |
| **EUQ-LoopMix-TURBO** | 146 | `eos` | PASS | PASS (turing=True machine=True computability=True) | 0 | no | 156.9 | 151.2 (146/146) | prefix=9, 22/192 (11.5%) |
| **EUQ-iMix-BALANCED** | 191 | `eos` | PASS | PASS (turing=True machine=True computability=True) | 0 | no | 143.1 | 124.4 (31/192) | prefix=9, 23/192 (12.0%) |
| **EUQ-iMix-TURBO (12GB Tier)** | 159 | `eos` | PASS | PASS (turing=True machine=True computability=True) | 0 | no | 158.5 | 150.7 (149/162) | prefix=9, 27/192 (14.1%) |

#### SQ-20 (Baseline) — Verbatim Output (192 tokens, `max_tokens`)

```text
Alan Turing’s 1936 paper, *On Computable Numbers*, mattered because it gave mathematics a precise definition of what it means for a problem to be "computable." Before Turing, the idea of a mechanical process for solving problems was intuitive but vague. He introduced the concept of a Turing machine—an abstract device that manipulates symbols according to simple rules—which provided a rigorous foundation for the idea of an algorithm.

This work shifted computation from a purely mechanical or engineering concern to a formal mathematical discipline. It established the limits of what can be calculated, showing that some problems are fundamentally unsolvable by any machine. By defining the boundaries of computation, Turing created the theoretical blueprint for modern computers, proving that machines could, in principle, perform any logical task that can be described by a finite set of rules.

In short, the paper transformed the abstract notion of "calculation" into a science. It gave future engineers
```

#### EUQ-LoopMix-QUALITY — Verbatim Output (171 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers,” mattered because it gave computing a precise mathematical foundation. Before Turing, the idea of a “machine” that could compute anything was vague and intuitive. He defined what it means for a function to be computable by introducing the concept of a Turing machine—a simple, abstract device that manipulates symbols according to rules. This gave mathematicians and engineers a clear way to reason about what can and cannot be calculated.

The paper also showed that some problems are unsolvable in principle, even with perfect machines. That insight changed the way people thought about computation: not every question has a mechanical answer, and some limits are built into mathematics itself. In doing so, Turing helped turn computing from a practical idea into a rigorous science, shaping the theory behind modern computers.
```

#### EUQ-LoopMix-BALANCED — Verbatim Output (192 tokens, `max_tokens`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers, with an Application to the Entscheidungsproblem,” mattered because it gave computing a precise mathematical foundation. Turing defined what it means for a function to be computable, showing that certain problems can be solved by mechanical procedures while others cannot. This transformed computing from a vague idea into a rigorous science.

The paper also introduced the Turing machine, an abstract model of computation that captures the essential idea of an algorithm: a machine that reads symbols, changes its state, and follows rules. This model became the conceptual ancestor of modern computers. By separating the idea of computation from any particular machine, Turing made it possible to study computation in general terms.

Most importantly, the paper showed that some mathematical questions are undecidable. That result reshaped logic, mathematics, and computer science by revealing limits to what machines can do. In doing so, it established the theoretical basis
```

#### EUQ-LoopMix-TURBO — Verbatim Output (146 tokens, `eos`)

```text
Alan Turing’s 1936 paper, "On Computable Numbers," mattered because it gave mathematics a precise way to define what a computable function is. By introducing the concept of a Turing machine, Turing showed that certain problems can be solved by a mechanical process, while others cannot. This gave a clear foundation for what computers could and could not do.

The paper also connected logic, computation, and undecidability. It showed that some questions about mathematical systems cannot be answered by any algorithm, which became a central idea in modern computing. In short, Turing’s work turned the idea of computation into a formal theory, shaping the theory behind modern computers and the limits of what they can compute.
```

#### EUQ-iMix-BALANCED — Verbatim Output (191 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers,” mattered because it gave computing a precise mathematical foundation. Before Turing, “computation” was often informal—something a person or machine could do, but without a clear definition of what was computable. His work defined an abstract model of computation, the Turing machine, and used it to explore limits of what can be calculated.

This mattered for the birth of modern computing because it shifted the field from practical devices to theory. Turing showed that some problems are not solvable by any mechanical procedure, which revealed both the power and the limits of computation. That insight became central to computer science, artificial intelligence, and the design of machines that can simulate logical processes.

In short, the paper turned computation into a rigorous subject. It provided the conceptual language for algorithms, programs, and machines, making modern computing possible as a discipline rather than just a collection of tools.
```

#### EUQ-iMix-TURBO (12GB Tier) — Verbatim Output (159 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers,” mattered because it gave mathematics a precise way to define what it means for a problem to be computable. Before Turing, “computable” was often used informally, but his work introduced a formal model of computation—the Turing machine—that could describe what a machine could do in principle.

This mattered for the birth of modern computing because it separated the idea of computation from any particular physical device. Turing showed that some problems are solvable by a general procedure, while others are not. That insight became foundational for computer science, logic, and artificial intelligence. In short, the paper turned “computation” into a rigorous mathematical concept, making the modern computer a natural extension of that idea.
```

### Prompt 4: Step-by-Step Math / Reasoning Prose (`p4_math_bakery_word_problem`)

> **User Prompt:** A bakery bakes 160 loaves of bread in the morning. It sells 3/8 of them before noon, then bakes 44 more loaves in the afternoon, and sells 25% of all available loaves before closing. How many loaves are left at the end of the day? Show your steps clearly and state the final answer.

| Model | Tokens | Stop | Coherent | Task Check | U+FFFD | Rep Loop | Plain tok/s | Tree-5 tok/s (Parity) | Prefix / Pos Match vs SQ-20 |
|---|---:|---|---|---|---|---|---:|---|---|
| **SQ-20 (Baseline)** | 105 | `eos` | PASS | PASS (ans_108=True steps_60_100_144_36=True) | 0 | no | 95.6 | 148.6 (105/105) | baseline (100.0%) |
| **EUQ-LoopMix-QUALITY** | 105 | `eos` | PASS | PASS (ans_108=True steps_60_100_144_36=True) | 0 | no | 146.1 | 230.7 (102/105) | prefix=105, 105/105 (100.0%) |
| **EUQ-LoopMix-BALANCED** | 105 | `eos` | PASS | PASS (ans_108=True steps_60_100_144_36=True) | 0 | no | 145.9 | 232.4 (102/105) | prefix=105, 105/105 (100.0%) |
| **EUQ-LoopMix-TURBO** | 89 | `eos` | PASS | PASS (ans_108=True steps_60_100_144_36=True) | 0 | no | 149.7 | 223.9 (89/89) | prefix=6, 28/105 (26.7%) |
| **EUQ-iMix-BALANCED** | 95 | `eos` | PASS | PASS (ans_108=True steps_60_100_144_36=True) | 0 | no | 141.8 | 205.0 (95/95) | prefix=22, 22/105 (21.0%) |
| **EUQ-iMix-TURBO (12GB Tier)** | 89 | `eos` | PASS | PASS (ans_108=True steps_60_100_144_36=True) | 0 | no | 157.0 | 245.2 (24/90) | prefix=6, 28/105 (26.7%) |

#### SQ-20 (Baseline) — Verbatim Output (105 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60 loaves

Remaining before afternoon baking: 160 − 60 = 100 loaves

Afternoon baking: 100 + 44 = 144 loaves

Sold before closing: 25% of 144 = 0.25 × 144 = 36 loaves

Left at end of day: 144 − 36 = 108 loaves

Final answer: 108 loaves
```

#### EUQ-LoopMix-QUALITY — Verbatim Output (105 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60 loaves

Remaining before afternoon baking: 160 − 60 = 100 loaves

Afternoon baking: 100 + 44 = 144 loaves

Sold before closing: 25% of 144 = 0.25 × 144 = 36 loaves

Left at end of day: 144 − 36 = 108 loaves

Final answer: 108 loaves
```

#### EUQ-LoopMix-BALANCED — Verbatim Output (105 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60 loaves

Remaining before afternoon baking: 160 − 60 = 100 loaves

Afternoon baking: 100 + 44 = 144 loaves

Sold before closing: 25% of 144 = 0.25 × 144 = 36 loaves

Left at end of day: 144 − 36 = 108 loaves

Final answer: 108 loaves
```

#### EUQ-LoopMix-TURBO — Verbatim Output (89 tokens, `eos`)

```text
Morning loaves: 160
Sold before noon: 3/8 × 160 = 60
Remaining before afternoon: 160 − 60 = 100
Afternoon loaves added: 100 + 44 = 144
Sold in afternoon: 25% × 144 = 36
Remaining at end of day: 144 − 36 = 108

Final answer: 108 loaves.
```

#### EUQ-iMix-BALANCED — Verbatim Output (95 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60

Remaining before afternoon baking: 160 − 60 = 100

Afternoon baking: 100 + 44 = 144

Sold before closing: 25% of 144 = 0.25 × 144 = 36

Left at end of day: 144 − 36 = 108

Final answer: 108 loaves
```

#### EUQ-iMix-TURBO (12GB Tier) — Verbatim Output (89 tokens, `eos`)

```text
Morning loaves: 160
Sold before noon: 3/8 × 160 = 60
Remaining before afternoon: 160 − 60 = 100
Afternoon loaves added: 100 + 44 = 144
Sold in afternoon: 25% × 144 = 36
Remaining at end of day: 144 − 36 = 108

Final answer: 108 loaves.
```

### Prompt 5: Clean Code + Explanation (`p5_code_merge_intervals`)

> **User Prompt:** Write a short, clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals, followed by a brief prose explanation of its time and space complexity.

| Model | Tokens | Stop | Coherent | Task Check | U+FFFD | Rep Loop | Plain tok/s | Tree-5 tok/s (Parity) | Prefix / Pos Match vs SQ-20 |
|---|---:|---|---|---|---|---|---:|---|---|
| **SQ-20 (Baseline)** | 185 | `eos` | PASS | PASS (def=True sort=True ast_ok=True O_nlogn=True) | 0 | no | 95.8 | 152.8 (185/185) | baseline (100.0%) |
| **EUQ-LoopMix-QUALITY** | 192 | `max_tokens` | PASS | PASS (def=True sort=True ast_ok=True O_nlogn=True) | 0 | no | 147.8 | 183.2 (187/192) | prefix=61, 67/192 (34.9%) |
| **EUQ-LoopMix-BALANCED** | 185 | `eos` | PASS | PASS (def=True sort=True ast_ok=True O_nlogn=True) | 0 | no | 147.7 | 202.4 (132/192) | prefix=161, 165/185 (89.2%) |
| **EUQ-LoopMix-TURBO** | 180 | `eos` | PASS | PASS (def=True sort=True ast_ok=True O_nlogn=True) | 0 | no | 150.8 | 186.2 (167/181) | prefix=0, 5/185 (2.7%) |
| **EUQ-iMix-BALANCED** | 186 | `eos` | PASS | PASS (def=True sort=True ast_ok=True O_nlogn=True) | 0 | no | 142.0 | 188.8 (139/186) | prefix=139, 139/186 (74.7%) |
| **EUQ-iMix-TURBO (12GB Tier)** | 189 | `eos` | PASS | PASS (def=True sort=True ast_ok=True O_nlogn=True) | 0 | no | 156.2 | 205.5 (126/189) | prefix=61, 67/189 (35.4%) |

#### SQ-20 (Baseline) — Verbatim Output (185 tokens, `eos`)

```text
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = [last_start, max(last_end, end)]
        else:
            merged.append([start, end])
    return merged

Time complexity: O(n log n), dominated by sorting the intervals by start time. After sorting, the merge pass is O(n). Space complexity: O(n) for the output list (and sorting overhead, depending on the sort implementation).
```

#### EUQ-LoopMix-QUALITY — Verbatim Output (192 tokens, `max_tokens`)

```text
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged

This function sorts the intervals by their start time, then scans them once, merging any interval that overlaps the current last interval. Sorting dominates the runtime, so the time complexity is O(n log n), where n is the number of intervals. The scan is O(n), and the output list uses O(n
```

#### EUQ-LoopMix-BALANCED — Verbatim Output (185 tokens, `eos`)

```text
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = [last_start, max(last_end, end)]
        else:
            merged.append([start, end])
    return merged

Time complexity: O(n log n), dominated by sorting the intervals by start time. After sorting, the merge pass is O(n).
Space complexity: O(n) for the output list (and sorting overhead, depending on the implementation).
```

#### EUQ-LoopMix-TURBO — Verbatim Output (180 tokens, `eos`)

```text
```python
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

Time complexity: O(n log n), dominated by sorting the intervals by start time. After sorting, the merge pass is O(n). Space complexity: O(n) for the sorted list and the output list (excluding input storage).
```

#### EUQ-iMix-BALANCED — Verbatim Output (186 tokens, `eos`)

```text
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = [last_start, max(last_end, end)]
        else:
            merged.append([start, end])
    return merged

Time complexity: O(n log n) due to sorting, where n is the number of intervals. After sorting, the merge pass is O(n).
Space complexity: O(n) for the output list (and sorting overhead, depending on implementation).
```

#### EUQ-iMix-TURBO (12GB Tier) — Verbatim Output (189 tokens, `eos`)

```text
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged

This function sorts the intervals by their start time, then scans them once, merging any interval that overlaps the current last interval. Time complexity is O(n log n) due to sorting, plus O(n) for the scan. Space complexity is O(n) for the output list (and sorting overhead).
```
