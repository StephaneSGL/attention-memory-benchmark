# Release history

## 1.2.0 · 19 December 2026

[Volume IV](papers/04-all-layer-kv-cache.pdf) extends pair selection to every attention layer on four models. [Volume V](papers/05-moe-cache.pdf) compares two ways to store a lower-precision cache on Qwen3-30B-A3B. [Volume VI](papers/06-independent-tests.pdf) adds two complete external test splits and three random controls. [Volume VII](papers/07-long-context.pdf) measures the growing cache after 131,072 input tokens.

| Study | Scored generations | Measured work |
|---|---:|---|
| 1 to 4 | 8,560 | Original trials and 960 separate timed replays in study 4 |
| 5 | 640 | Native and packed, four models, three lengths |
| 6 | 240 | Native, fixed and guided, three lengths |
| 7 | 14,946 | 2,491 questions under six policies |
| 8 | 27 | Eight inventory questions and one extended response under three policies |
| **Total** | **24,413** | **Eight studies on five models** |

The 48 cumulative checkpoints in study 8 belong to three responses. Each response counts once. Studies 5, 6 and 8 reuse the same eight inventory questions. The 64 short questions recur in studies 3 through 6. The public tables summarize observations. Original third-party questions and generated answers from studies 7 and 8 are excluded.

The [previous release](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark/tree/2c041aada17e9b523606b4045e320c979701b40d) remains available. The seven original CSVs, the first three papers and the license are unchanged.

## 1.1.0 · 19 December 2026

[Volume III](papers/03-physical-kv-cache.pdf) adds a fourth GPU campaign. It tests whether physically discarding zero-weight KV entries reduces storage, peak allocation and inference time. The five-layer packed reader retained the aggregate native score of 138/256. Three answers became correct and three became wrong. Live allocation after prefill fell, while peak memory and overall throughput did not improve.

| Measurement | 1.0.0 | 1.1.0 |
|---|---:|---:|
| GPU campaigns | 3 | 4 |
| GPU models | 5 | 5 |
| Distinct questions | 80 | 80 |
| Model settings | 311 | 331 |
| Graded generations | 7,280 | 8,560 |
| Free-generation batches | 1,008 | 1,168 |
| Fixed-continuation timing batches | 0 | 960 |
| Research papers | 2 | 3 |

The new release appends campaign 4 to the existing trial, timing and score tables. All earlier rows, original inputs, checkpoint revisions and the first two papers are unchanged. New tables report eight physical cache comparisons, 512 full-versus-packed pairs and 960 timed batches. The verifier checks the comparisons independently from the recorded measurements.

## 1.0.0 · 18 December 2026

The [original release](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark/tree/0a7590feb486d882c57d80788ecf37056f52a5ca) contains the Qwen4 pilot, the four-model layer sweep, the held-out comparison of attention rules, a separate CPU diagnostic on Phi 3.5 Mini and ten mathematical reference checks.

Stephane LEOPOLD and AI assisted
