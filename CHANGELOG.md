# Release history

## Study 16 · 20 December 2026

[Mixed and uniform KV caches at a fixed memory budget](GUIDE-16.md) · [White PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget.pdf) · [Black PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget-black.pdf)

The same BF16 Qwen3 model ran with three cache policies and 512 MiB of KV storage per GPU. The study reports 360 measured requests, 2,027,520 input tokens and 18 excluded warm-up requests. The separate interrupted FP8 control has 78 saved requests and contributes no primary observations. [Numerical results](studies/16-results.json) · [Evidence](studies/16-evidence.zip) · [White and black figures](FIGURES.md)

The published results include a standalone verifier and the source for both PDF editions. This addition leaves the existing numbered releases and their data unchanged.

## PDF editions · 20 December 2026

All 13 papers and three notes are available with white and black backgrounds. The revised layout uses embedded fonts and vector graphics. The diagrams summarize the original measurements. Study numbers, data, scores and conclusions are unchanged. The companion charts follow the same two themes. The original source commits remain available under their existing Git tags.

## 1.3.0 · 19 December 2026

Seven new studies cover answer choice, serving, reading and writing. The release adds six papers, three research notes, three offline comparisons and 15 tables. Earlier tables and PDF files remain unchanged. The software attribution terms now explicitly cover the new verification scripts and HTML viewer code.

| Study | Unit of analysis | Main evidence |
|---|---|---|
| 9 | 26,074 MMLU-Pro and MMLU items, three policies | Choice accuracy ([white](papers/09-choice-quality.pdf) · [black](papers/09-choice-quality-black.pdf)) |
| 10 | 34,982 direct-choice items, five policies | [Choice data](studies/09-11/choices-10.csv) |
| 11 | 96 timing observations at 8K and 32K | Matched timings ([white](papers/10-11-accuracy-and-speed.pdf) · [black](papers/10-11-accuracy-and-speed-black.pdf)) |
| 12 | Seven load settings and two cache policies | Server capacity ([white](papers/12-concurrent-serving.pdf) · [black](papers/12-concurrent-serving-black.pdf)) |
| 13 | 384 synthetic questions under five policies | Controlled long contexts ([white](papers/13-long-context-quality.pdf) · [black](papers/13-long-context-quality-black.pdf)) |
| 14 | 2,266 questions on 294 natural documents | Public documents ([white](papers/14-real-documents.pdf) · [black](papers/14-real-documents-black.pdf)) |
| 15 | 5,091 paired requests and a separate 12-pair supplement | Reading and writing ([white](papers/15-reading-and-writing.pdf) · [black](papers/15-reading-and-writing-black.pdf)) |

Studies 9 and 10 score choices directly. The Study 15 supplement reuses documents from Study 14. The 640 items in the assembled files are a subset of the 4,883 short questions. Summing these counts would overstate independent evidence.

The notes revisit answer format ([white](papers/note-07-response-format.pdf) · [black](papers/note-07-response-format-black.pdf)), expert routing ([white](papers/note-10-router-calibration.pdf) · [black](papers/note-10-router-calibration-black.pdf)) and accuracy margins and decoding ([white](papers/note-06-09-accuracy-speed-audit.pdf) · [black](papers/note-06-09-accuracy-speed-audit-black.pdf)). The [GitHub v1.2.0 release](https://github.com/StephaneSGL/attention-memory-benchmark/releases/tag/v1.2.0) and [Hugging Face v1.2.0 revision](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark/tree/f571b13685d78448c724138298acadf9df60c34d) remain available.

## 1.2.0 · 19 December 2026

Volume IV ([white](papers/04-all-layer-kv-cache.pdf) · [black](papers/04-all-layer-kv-cache-black.pdf)) extends pair selection to every attention layer on four models. Volume V ([white](papers/05-moe-cache.pdf) · [black](papers/05-moe-cache-black.pdf)) compares two ways to store a lower-precision cache on Qwen3-30B-A3B. Volume VI ([white](papers/06-independent-tests.pdf) · [black](papers/06-independent-tests-black.pdf)) adds two complete external test splits and three random controls. Volume VII ([white](papers/07-long-context.pdf) · [black](papers/07-long-context-black.pdf)) measures the growing cache after 131,072 input tokens.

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

Volume III ([white](papers/03-physical-kv-cache.pdf) · [black](papers/03-physical-kv-cache-black.pdf)) adds a fourth GPU campaign. It tests whether physically discarding zero-weight KV entries reduces storage, peak allocation and inference time. The five-layer packed reader retained the aggregate native score of 138/256. Three answers became correct and three became wrong. Live allocation after prefill fell, while peak memory and overall throughput did not improve.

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
