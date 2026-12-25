# Inkling-2-Mini Real-Prose, Balanced 160-Pos KL & Exclusive VRAM Receipts (v2.1, RTX 3090)

End-to-end greedy (`temp=0`, native Inkling-2-Mini chat template with `Thinking effort level: 0`,
`max_tokens=512`, `ctx=4096`) prose generation, **isolated subprocess Python unit-test execution** (`6/6` tests),
full automated task auditing on **BOTH** `plain_b1` and `dspark_tree5`, **balanced 5-prompt non-concatenated
160-position KL/Top-1** (`32` next-token positions per prompt in fresh contexts), and **exclusive process GPU VRAM**
measured via per-PID `nvidia-smi` + device load delta.

## Summary Comparison (`ctx=4096`, `max_tokens=512`)

| Model | File (GiB) | Exclusive PID VRAM (Load / +DSpark) | Plain Coh / Task / EOS | Tree-5 Coh / Task / EOS | Plain B=1 (tok/s) | Tree-5 (tok/s) | Tree-5 Exact | 160-pos Mean KL | 160-pos p99 KL | 160-pos Top-1 |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| **SQ-20 (Baseline)** | 18.02 | 19.35 / 19.59 GiB | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 | 108.2 | 126.2 | 1/5 | 0.00000 (ref) | 0.00000 (ref) | 100.00% (ref) |
| **EUQ-LoopMix-QUALITY** | 12.61 | 13.58 / 13.97 GiB | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 | 171.5 | 183.6 | 0/5 | 0.03740 | 0.32363 | 92.50% (148/160) |
| **EUQ-LoopMix-BALANCED** | 12.48 | 13.46 / 13.85 GiB | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 | 172.9 | 190.5 | 1/5 | 0.03150 | 0.21160 | 96.25% (154/160) |
| **EUQ-LoopMix-TURBO** | 10.86 | 11.83 / 12.22 GiB | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 | 182.0 | 199.0 | 1/5 | 0.04900 | 0.48667 | 94.38% (151/160) |
| **EUQ-iMix-BALANCED** | 12.48 | 13.46 / 13.85 GiB | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 | 171.1 | 190.9 | 1/5 | 0.03064 | 0.22038 | 94.38% (151/160) |
| **EUQ-iMix-TURBO** | 10.86 | 11.83 / 12.22 GiB | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 | 181.9 | 212.8 | 0/5 | 0.04587 | 0.37114 | 95.62% (153/160) |

## 12 GB GPU Exclusive VRAM Audit (`EUQ-iMix-TURBO`, `10.86 GiB` cartridge)

| Context | Mode | Exclusive PID VRAM (After Load) | Exclusive PID VRAM (After Plain B=1) | Exclusive PID VRAM (+DSpark Tree-5) | Device Load Delta | Process VRAM < 12.0 GiB? |
|---:|---|---:|---:|---:|---:|---|
| 4096 | Plain B=1 / +DSpark | 11.83 GiB | 11.84 GiB | 12.22 GiB | 11.84 GiB | Proc <12 GiB plain (dev post-load 12.08 GiB; phys 12 GB boot queued); NO (+DSpark >12 GiB) |
| 2048 | Plain B=1 / +DSpark | 11.77 GiB | 11.78 GiB | 12.13 GiB | 11.78 GiB | Proc <12 GiB plain (dev post-load 12.02 GiB; phys 12 GB boot queued); NO (+DSpark >12 GiB) |

## Balanced Per-Prompt Logit Fidelity (32 Fresh-Context Next-Token Positions Each)

| Model | P1 Expository (KL / Top-1) | P2 Narrative (KL / Top-1) | P3 Turing (KL / Top-1) | P4 Math (KL / Top-1) | P5 Python (KL / Top-1) | Overall 160-pos (KL / Top-1) |
|---|---|---|---|---|---|---|
| **EUQ-LoopMix-QUALITY** | 0.0353 / 30/32 | 0.0580 / 27/32 | 0.0301 / 29/32 | 0.0446 / 30/32 | 0.0190 / 32/32 | **0.03740 / 92.50%** |
| **EUQ-LoopMix-BALANCED** | 0.0138 / 30/32 | 0.0556 / 30/32 | 0.0345 / 30/32 | 0.0282 / 32/32 | 0.0255 / 32/32 | **0.03150 / 96.25%** |
| **EUQ-LoopMix-TURBO** | 0.0297 / 31/32 | 0.0831 / 29/32 | 0.0760 / 29/32 | 0.0386 / 31/32 | 0.0176 / 31/32 | **0.04900 / 94.38%** |
| **EUQ-iMix-BALANCED** | 0.0195 / 30/32 | 0.0463 / 30/32 | 0.0486 / 29/32 | 0.0185 / 30/32 | 0.0203 / 32/32 | **0.03064 / 94.38%** |
| **EUQ-iMix-TURBO** | 0.0241 / 32/32 | 0.1005 / 29/32 | 0.0587 / 29/32 | 0.0293 / 31/32 | 0.0167 / 32/32 | **0.04587 / 95.62%** |

## Per-Prompt Audit & Verbatim Outputs (`max_tokens=512`)

### Prompt 1: Expository Prose (`p1_expository_bandwidth`)

> **User Prompt:** Write a clear, well-structured paragraph explaining why memory bandwidth rather than floating-point compute limits single-user autoregressive LLM decoding on modern GPUs.

| Model | Plain (toks / stop / task) | Tree-5 (toks / stop / task / parity) | Plain tok/s | Tree-5 tok/s |
|---|---|---|---|---:|
| **SQ-20 (Baseline)** | 142t / `eos` / PASS (bw=True compute=True weights=True) | 143t / `eos` / PASS (bw=True compute=True weights=True) / 116/143 | 109.2 | 99.9 |
| **EUQ-LoopMix-QUALITY** | 142t / `eos` / PASS (bw=True compute=True weights=True) | 157t / `eos` / PASS (bw=True compute=True weights=True) / 96/157 | 172.9 | 166.2 |
| **EUQ-LoopMix-BALANCED** | 159t / `eos` / PASS (bw=True compute=True weights=True) | 159t / `eos` / PASS (bw=True compute=True weights=True) / 159/159 | 174.0 | 177.8 |
| **EUQ-LoopMix-TURBO** | 140t / `eos` / PASS (bw=True compute=True weights=True) | 136t / `eos` / PASS (bw=True compute=True weights=True) / 10/140 | 183.5 | 175.4 |
| **EUQ-iMix-BALANCED** | 187t / `eos` / PASS (bw=True compute=True weights=True) | 201t / `eos` / PASS (bw=True compute=True weights=True) / 91/201 | 172.3 | 165.8 |
| **EUQ-iMix-TURBO** | 145t / `eos` / PASS (bw=True compute=True weights=True) | 142t / `eos` / PASS (bw=True compute=True weights=True) / 60/145 | 183.3 | 191.5 |

#### SQ-20 (Baseline) — Plain B=1 Verbatim (142 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is memory-bandwidth-bound rather than compute-bound because each generated token requires reading the model’s weights and relevant KV-cache state from memory, while performing relatively little arithmetic per byte. In a single-user setting, the batch size is small, so the GPU cannot amortize weight reads across many sequences; the arithmetic intensity is low. As a result, the bottleneck is how quickly data can be moved from memory to the compute units, not how many floating-point operations the GPU can execute. Even high-end GPUs with large FLOP counts spend much of their time waiting for memory, making bandwidth the limiting factor for latency and throughput.
```

#### EUQ-LoopMix-QUALITY — Plain B=1 Verbatim (142 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is limited by memory bandwidth rather than floating-point compute because each token generation requires reading the entire model’s weights from memory, while the actual arithmetic performed per token is relatively small. In autoregressive decoding, the model processes one token at a time, so the arithmetic intensity—the ratio of FLOPs to bytes moved—is low. Modern GPUs have enormous peak FLOPs, but they must repeatedly stream large parameter matrices from HBM to compute units; this data movement becomes the bottleneck. As a result, the GPU spends more time waiting for weights to arrive than executing math, making memory bandwidth the limiting factor rather than raw compute throughput.
```

#### EUQ-LoopMix-BALANCED — Plain B=1 Verbatim (159 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is typically memory-bandwidth-bound rather than compute-bound because each generated token requires reading the model’s weights and KV-cache state from memory, while the arithmetic performed per token is relatively small. In autoregressive decoding, the model processes one token at a time, so the batch size is effectively one; this means the GPU cannot amortize weight reads across many requests. As a result, the time to generate a token is dominated by how quickly data can be fetched from memory, not by how many floating-point operations the GPU can execute. Even though modern GPUs have very high peak FLOPS, the low arithmetic intensity of single-token decoding leaves compute units underutilized, making memory bandwidth the primary bottleneck.
```

#### EUQ-LoopMix-TURBO — Plain B=1 Verbatim (140 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is limited by memory bandwidth rather than floating-point compute because each generated token requires reading the model’s weights and the growing KV cache from memory, while the arithmetic performed per token is relatively small. In a single-request setting, the GPU cannot amortize weight reads across many users, so the bottleneck is the time needed to move data from memory to the compute units, not the number of FLOPs available. As sequence length grows, the KV cache also increases memory traffic, making bandwidth the dominant constraint. Thus, decoding speed is governed by how quickly the GPU can stream weights and context, not by its peak floating-point throughput.
```

#### EUQ-iMix-BALANCED — Plain B=1 Verbatim (187 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is typically memory-bandwidth-bound rather than compute-bound because each generated token requires reading the full model weights from GPU memory, while the arithmetic performed per token is relatively small. In autoregressive decoding, the model processes one token at a time, so the batch size is effectively one and the arithmetic intensity—the ratio of FLOPs to bytes moved—is low. Modern GPUs have very high floating-point throughput, but that capacity is underutilized when the workload is dominated by streaming weights and KV-cache data rather than dense matrix multiplication. As a result, the time per token is governed more by how quickly memory can supply parameters and activations than by how many operations the GPU can execute. This is why optimizations such as quantization, KV-cache management, and efficient memory layouts often improve decoding speed more than simply increasing raw compute.
```

#### EUQ-iMix-TURBO — Plain B=1 Verbatim (145 tokens, `eos`)

```text
Single-user autoregressive LLM decoding is memory-bandwidth-bound rather than compute-bound because each generated token requires reading the model’s weights and KV-cache state from memory, while the arithmetic performed per token is relatively small. In a single-user setting, there is little batching or parallelism to amortize weight-fetch costs, so the GPU spends most of its time moving data rather than doing useful floating-point work. As a result, throughput is limited by how quickly memory can supply weights and activations, not by the GPU’s peak FLOPS. This is why decoding latency is often dominated by memory traffic and cache/memory access patterns rather than by raw compute.
```

### Prompt 2: Narrative / Creative Prose (`p2_narrative_midnight_flight`)

> **User Prompt:** Write a short, vivid scene about an engineer debugging a faint telemetry signal on a rainy midnight flight.

| Model | Plain (toks / stop / task) | Tree-5 (toks / stop / task / parity) | Plain tok/s | Tree-5 tok/s |
|---|---|---|---|---:|
| **SQ-20 (Baseline)** | 190t / `eos` / PASS (setting=True signal=True) | 169t / `eos` / PASS (setting=True signal=True) / 55/190 | 108.4 | 91.5 |
| **EUQ-LoopMix-QUALITY** | 199t / `eos` / PASS (setting=True signal=True) | 231t / `eos` / PASS (setting=True signal=True) / 48/231 | 171.0 | 140.8 |
| **EUQ-LoopMix-BALANCED** | 175t / `eos` / PASS (setting=True signal=True) | 169t / `eos` / PASS (setting=True signal=True) / 45/175 | 174.0 | 136.2 |
| **EUQ-LoopMix-TURBO** | 190t / `eos` / PASS (setting=True signal=True) | 195t / `eos` / PASS (setting=True signal=True) / 65/195 | 181.9 | 147.5 |
| **EUQ-iMix-BALANCED** | 307t / `eos` / PASS (setting=True signal=True) | 191t / `eos` / PASS (setting=True signal=True) / 19/307 | 167.9 | 142.4 |
| **EUQ-iMix-TURBO** | 193t / `eos` / PASS (setting=True signal=True) | 194t / `eos` / PASS (setting=True signal=True) / 123/194 | 181.6 | 158.3 |

#### SQ-20 (Baseline) — Plain B=1 Verbatim (190 tokens, `eos`)

```text
The rain drummed against the cabin glass like a restless heartbeat. Mara leaned over the glowing console, her fingers hovering above the keys. The telemetry signal—a faint, stuttering pulse—flickered across the screen, barely above the static.

She adjusted the gain, her breath fogging the monitor. A ripple of data surged, then vanished. Outside, the city lights blurred into streaks of amber and blue. She traced the signal’s path with her eyes, the hum of the engines a low, steady rhythm beneath her focus.

A single, clear frequency emerged—a whisper of confirmation. Mara exhaled, the tension in her shoulders melting as the signal steadied. The rain kept falling, but for a moment, the world narrowed to that one stubborn, flickering line of light.
```

#### EUQ-LoopMix-QUALITY — Plain B=1 Verbatim (199 tokens, `eos`)

```text
The rain hammered the cabin glass like a frantic heartbeat, blurring the runway lights into bruised smears of amber. Elias leaned over the console, his fingers hovering above the keypad. The telemetry signal—a ghostly flicker of data—was barely holding its breath.

He traced the waveform with a stylus, watching the jagged line stutter and swell. A faint hum of static filled the silence, a low-frequency groan that felt like the plane itself was struggling to breathe. He adjusted the gain, the screen flickering with a stubborn, stubborn light.

Outside, the storm raged, but inside, the world narrowed to the glow of the monitor and the steady rhythm of his own pulse. He didn't need to fix the storm; he just needed to hear the signal clearly enough to know it was still alive.
```

#### EUQ-LoopMix-BALANCED — Plain B=1 Verbatim (175 tokens, `eos`)

```text
The rain drummed against the cabin glass like a restless heartbeat. Mara leaned over the console, her fingers hovering above the keyboard. The telemetry signal—a faint, trembling pulse—flickered across the screen, barely holding its own against the static.

She adjusted the gain, her breath fogging the cold air. The signal sharpened, a thin thread of data threading through the noise. Outside, the runway lights blurred into streaks of amber, but inside, the world narrowed to the glow of the monitor and the steady rhythm of her own pulse.

A small jolt of relief rippled through her as the signal stabilized. She exhaled, the rain still hammering the glass, but the problem—for now—was solved.
```

#### EUQ-LoopMix-TURBO — Plain B=1 Verbatim (190 tokens, `eos`)

```text
The rain hammered the cabin glass like a restless drum, blurring the runway lights into trembling amber streaks. Mara leaned over the console, her breath fogging the screen as she traced the faint telemetry pulse—a ghostly blip buried beneath static. The signal flickered, weak and erratic, like a heartbeat trying to survive a storm.

She adjusted the gain, her fingers trembling slightly. The data stream stuttered, then steadied, revealing a tiny anomaly: a drift in the sensor array, barely a whisper in the noise. She logged the coordinates, her voice low and steady, as the plane shuddered through the turbulence. Outside, the rain drowned the world in gray, but inside, the signal held—fragile, alive, and just barely enough to keep the machine from falling silent.
```

#### EUQ-iMix-BALANCED — Plain B=1 Verbatim (307 tokens, `eos`)

```text
The cabin hummed with the low, relentless drone of the engines, a sound that seemed to swallow the world outside. Mara sat hunched over a glowing console, her fingers dancing across the keys. Outside, rain lashed the glass in violent, rhythmic streaks, blurring the darkness into a chaotic smear of gray and black.

The telemetry signal was a ghost—a faint, flickering pulse buried beneath the static of the system. She leaned closer, her breath fogging the screen slightly. The numbers jittered, unpredictable, like a heartbeat trying to find its rhythm in the noise.

She adjusted the filter, her eyes widening as the signal sharpened. For a moment, the data stabilized, a clear, steady line cutting through the chaos. Then, it faltered again, fading into the static. Mara sighed, her shoulders slumping slightly, but her focus remained sharp. The rain outside didn't matter; the signal was the only thing that did.

She reached for the headset, her voice barely audible over the hum of the engines. "We're getting a clean read," she whispered, her voice steady despite the tension in her chest. The faint pulse grew stronger, a beacon in the storm. Mara smiled, a small, private victory in the dark.
```

#### EUQ-iMix-TURBO — Plain B=1 Verbatim (193 tokens, `eos`)

```text
The rain hammered the cabin glass like a frantic drumbeat, blurring the runway lights into smeared amber streaks. Mara, the engineer, leaned over the console, her breath fogging the cold glass. The telemetry signal—a faint, stuttering pulse—was barely a whisper in the static.

She traced the waveform with a trembling finger, her eyes darting between the flickering graph and the darkened horizon. The signal flickered, then vanished, leaving only a ghost of data. She adjusted the antenna, her hands steady despite the chill, listening to the hum of the engine and the relentless rain.

The signal flickered again, a faint, stubborn echo. She breathed in, steadying her focus, and the telemetry stabilized—a thin, persistent thread in the storm.
```

### Prompt 3: Historical / Factual Prose (`p3_historical_turing_1936`)

> **User Prompt:** Write a brief essay explaining why Alan Turing's 1936 paper 'On Computable Numbers' mattered for the birth of modern computing.

| Model | Plain (toks / stop / task) | Tree-5 (toks / stop / task / parity) | Plain tok/s | Tree-5 tok/s |
|---|---|---|---|---:|
| **SQ-20 (Baseline)** | 218t / `eos` / PASS (turing=True machine=True computability=True) | 183t / `eos` / PASS (turing=True machine=True computability=True) / 148/218 | 107.8 | 102.1 |
| **EUQ-LoopMix-QUALITY** | 170t / `eos` / PASS (turing=True machine=True computability=True) | 170t / `eos` / PASS (turing=True machine=True computability=True) / 169/170 | 171.9 | 147.4 |
| **EUQ-LoopMix-BALANCED** | 203t / `eos` / PASS (turing=True machine=True computability=True) | 233t / `eos` / PASS (turing=True machine=True computability=True) / 16/233 | 172.3 | 139.9 |
| **EUQ-LoopMix-TURBO** | 147t / `eos` / PASS (turing=True machine=True computability=True) | 146t / `eos` / PASS (turing=True machine=True computability=True) / 69/147 | 183.6 | 182.1 |
| **EUQ-iMix-BALANCED** | 226t / `eos` / PASS (turing=True machine=True computability=True) | 211t / `eos` / PASS (turing=True machine=True computability=True) / 95/226 | 171.0 | 150.7 |
| **EUQ-iMix-TURBO** | 159t / `eos` / PASS (turing=True machine=True computability=True) | 162t / `eos` / PASS (turing=True machine=True computability=True) / 151/162 | 182.8 | 177.9 |

#### SQ-20 (Baseline) — Plain B=1 Verbatim (218 tokens, `eos`)

```text
Alan Turing’s 1936 paper, *On Computable Numbers*, mattered because it gave mathematics a precise definition of what it means for a problem to be "computable." Before Turing, the idea of a mechanical process for solving problems was intuitive but vague. He introduced the concept of a Turing machine—an abstract device that manipulates symbols according to simple rules—which provided a rigorous foundation for the idea of an algorithm.

This work shifted computation from a purely mechanical or engineering concern to a formal mathematical discipline. It established the limits of what can be calculated, showing that some problems are fundamentally unsolvable by any machine. By defining the boundaries of computation, Turing created the theoretical blueprint for modern computers, proving that the logic of calculation could be formalized and mechanized.

In short, the paper transformed the abstract notion of "solving a problem" into a precise, testable concept. It laid the groundwork for all subsequent work in computer science, proving that the machines we build today are direct descendants of this 1936 theoretical framework.
```

#### EUQ-LoopMix-QUALITY — Plain B=1 Verbatim (170 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers,” mattered because it gave computing a precise mathematical foundation. Before Turing, the idea of a “machine” that could compute anything was vague and intuitive. He defined what it means for a function to be computable by introducing the concept of a Turing machine—a simple, abstract device that manipulates symbols according to rules. This gave mathematicians and engineers a clear way to reason about what can and cannot be computed.

The paper also showed that some problems are unsolvable in principle, even with perfect machines. That insight changed the way people thought about computation: not as a limitless tool, but as a bounded system with fundamental limits. In doing so, Turing helped turn computing from a practical idea into a rigorous science, shaping the theory behind modern computers.
```

#### EUQ-LoopMix-BALANCED — Plain B=1 Verbatim (203 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers, with an Application to the Entscheidungsproblem,” mattered because it gave computing a precise mathematical foundation. Turing defined what it means for a function to be computable, showing that certain problems can be solved by mechanical procedures while others cannot. This transformed computing from a vague idea into a rigorous science.

The paper also introduced the concept of a universal machine, a simple abstract device capable of carrying out any computable process. That idea became the conceptual ancestor of the modern computer. By separating computation from any particular physical machine, Turing made it possible to think about computers as general-purpose systems rather than fixed tools.

Most importantly, the paper clarified the limits of computation. It showed that some questions are undecidable, meaning no algorithm can answer them in all cases. This insight shaped later work in artificial intelligence, programming, and theoretical computer science, and it remains central to our understanding of what computers can and cannot do.
```

#### EUQ-LoopMix-TURBO — Plain B=1 Verbatim (147 tokens, `eos`)

```text
Alan Turing’s 1936 paper, "On Computable Numbers," mattered because it gave mathematics a precise way to define what a computable function is. By introducing the concept of a Turing machine, Turing showed that certain problems can be solved by a mechanical process, while others cannot. This gave a clear foundation for what computers can and cannot do.

The paper also connected logic, computation, and undecidability. It showed that some questions about mathematical systems are inherently unanswerable by any algorithm, which became a central idea in modern computing. In short, Turing’s work turned the idea of computation into a formal theory, shaping the theory behind modern computers and the limits of what they can compute.
```

#### EUQ-iMix-BALANCED — Plain B=1 Verbatim (226 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers,” mattered because it gave computing a precise mathematical foundation. Before Turing, “computation” was often described informally, but his work defined what it means for a problem to be mechanically solvable. By introducing the concept of a Turing machine, he showed that any computable process could be represented as a set of simple, mechanical rules.

This mattered for the birth of modern computing because it turned the idea of a “machine that computes” into a rigorous theory. Turing’s framework made it possible to ask fundamental questions about what machines can and cannot do, including limits on prediction, decision-making, and automation. In doing so, he laid the groundwork for algorithms, programming, and the digital computer as we know it.

In short, the paper transformed computation from a vague notion into a formal science. It gave future computer scientists a language and a model for designing machines that could perform calculations, process information, and solve problems. That is why it is often considered one of the foundational texts of modern computing.
```

#### EUQ-iMix-TURBO — Plain B=1 Verbatim (159 tokens, `eos`)

```text
Alan Turing’s 1936 paper, “On Computable Numbers,” mattered because it gave mathematics a precise way to define what it means for a problem to be computable. Before Turing, “computable” was often used informally, but his work introduced a formal model of computation—the Turing machine—that could describe what a machine could do in principle.

This mattered for the birth of modern computing because it separated the idea of computation from any particular physical device. Turing showed that some problems are solvable by a mechanical process, while others are not. That insight became foundational for computer science, logic, and artificial intelligence. In short, the paper turned “computation” into a rigorous mathematical concept, making the modern computer a natural extension of that idea.
```

### Prompt 4: Step-by-Step Math / Reasoning Prose (`p4_math_bakery_word_problem`)

> **User Prompt:** A bakery bakes 160 loaves of bread in the morning. It sells 3/8 of them before noon, then bakes 44 more loaves in the afternoon, and sells 25% of all available loaves before closing. How many loaves are left at the end of the day? Show your steps clearly and state the final answer.

| Model | Plain (toks / stop / task) | Tree-5 (toks / stop / task / parity) | Plain tok/s | Tree-5 tok/s |
|---|---|---|---|---:|
| **SQ-20 (Baseline)** | 105t / `eos` / PASS (ans_108=True steps=True err=False) | 105t / `eos` / PASS (ans_108=True steps=True err=False) / 102/105 | 108.1 | 162.6 |
| **EUQ-LoopMix-QUALITY** | 88t / `eos` / PASS (ans_108=True steps=True err=False) | 96t / `eos` / PASS (ans_108=True steps=True err=False) / 61/96 | 171.0 | 243.4 |
| **EUQ-LoopMix-BALANCED** | 105t / `eos` / PASS (ans_108=True steps=True err=False) | 105t / `eos` / PASS (ans_108=True steps=True err=False) / 102/105 | 172.2 | 271.1 |
| **EUQ-LoopMix-TURBO** | 89t / `eos` / PASS (ans_108=True steps=True err=False) | 89t / `eos` / PASS (ans_108=True steps=True err=False) / 89/89 | 180.8 | 254.5 |
| **EUQ-iMix-BALANCED** | 95t / `eos` / PASS (ans_108=True steps=True err=False) | 95t / `eos` / PASS (ans_108=True steps=True err=False) / 95/95 | 172.4 | 246.1 |
| **EUQ-iMix-TURBO** | 89t / `eos` / PASS (ans_108=True steps=True err=False) | 90t / `eos` / PASS (ans_108=True steps=True err=False) / 24/90 | 181.2 | 284.2 |

#### SQ-20 (Baseline) — Plain B=1 Verbatim (105 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60 loaves

Remaining after noon: 160 − 60 = 100 loaves

Afternoon baking: 100 + 44 = 144 loaves

Sold before closing: 25% of 144 = 0.25 × 144 = 36 loaves

Left at end of day: 144 − 36 = 108 loaves

Final answer: 108 loaves
```

#### EUQ-LoopMix-QUALITY — Plain B=1 Verbatim (88 tokens, `eos`)

```text
Morning loaves: 160
Sold before noon: 3/8 × 160 = 60
Remaining after noon: 160 − 60 = 100
Afternoon baking: 100 + 44 = 144
Sold before closing: 25% × 144 = 36
Left at end of day: 144 − 36 = 108

Final answer: 108 loaves.
```

#### EUQ-LoopMix-BALANCED — Plain B=1 Verbatim (105 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60 loaves

Remaining after noon: 160 − 60 = 100 loaves

Afternoon baking: 100 + 44 = 144 loaves

Sold before closing: 25% of 144 = 0.25 × 144 = 36 loaves

Left at end of day: 144 − 36 = 108 loaves

Final answer: 108 loaves
```

#### EUQ-LoopMix-TURBO — Plain B=1 Verbatim (89 tokens, `eos`)

```text
Morning loaves: 160
Sold before noon: 3/8 × 160 = 60
Remaining before afternoon: 160 − 60 = 100
Afternoon loaves added: 100 + 44 = 144
Sold in afternoon: 25% × 144 = 36
Remaining at end of day: 144 − 36 = 108

Final answer: 108 loaves.
```

#### EUQ-iMix-BALANCED — Plain B=1 Verbatim (95 tokens, `eos`)

```text
Morning loaves: 160

Sold before noon: 3/8 × 160 = 60

Remaining before afternoon baking: 160 − 60 = 100

Afternoon baking: 100 + 44 = 144

Sold before closing: 25% of 144 = 0.25 × 144 = 36

Left at end of day: 144 − 36 = 108

Final answer: 108 loaves
```

#### EUQ-iMix-TURBO — Plain B=1 Verbatim (89 tokens, `eos`)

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

| Model | Plain (toks / stop / task) | Tree-5 (toks / stop / task / parity) | Plain tok/s | Tree-5 tok/s |
|---|---|---|---|---:|
| **SQ-20 (Baseline)** | 185t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) | 185t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) / 185/185 | 107.9 | 174.8 |
| **EUQ-LoopMix-QUALITY** | 176t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) | 211t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) / 123/211 | 170.8 | 220.1 |
| **EUQ-LoopMix-BALANCED** | 185t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) | 218t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) / 132/218 | 172.3 | 227.5 |
| **EUQ-LoopMix-TURBO** | 180t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) | 189t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) / 69/189 | 180.4 | 235.5 |
| **EUQ-iMix-BALANCED** | 186t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) | 171t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) / 143/186 | 172.0 | 249.5 |
| **EUQ-iMix-TURBO** | 190t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) | 189t / `eos` / PASS (exec=6/6 O_nlogn=True O_n=True) / 147/190 | 180.4 | 251.9 |

#### SQ-20 (Baseline) — Plain B=1 Verbatim (185 tokens, `eos`)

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

#### EUQ-LoopMix-QUALITY — Plain B=1 Verbatim (176 tokens, `eos`)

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

Time complexity: O(n log n), dominated by sorting the intervals by start time. After sorting, the merge pass is O(n).
Space complexity: O(n) for the output list (and sorting overhead, depending on the implementation).
```

#### EUQ-LoopMix-BALANCED — Plain B=1 Verbatim (185 tokens, `eos`)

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

#### EUQ-LoopMix-TURBO — Plain B=1 Verbatim (180 tokens, `eos`)

````text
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

Time complexity: O(n log n), dominated by sorting the intervals by start time. After sorting, the merge pass is O(n). Space complexity: O(n) for the output list (and sorting overhead, depending on the implementation).
````

#### EUQ-iMix-BALANCED — Plain B=1 Verbatim (186 tokens, `eos`)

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

#### EUQ-iMix-TURBO — Plain B=1 Verbatim (190 tokens, `eos`)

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

This function sorts the intervals by their start time, then scans them once, merging any interval that overlaps the current last merged interval. Time complexity is O(n log n) due to sorting, plus O(n) for the scan. Space complexity is O(n) for the output list (and sorting overhead).
```
