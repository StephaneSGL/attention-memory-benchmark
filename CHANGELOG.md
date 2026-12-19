# Release history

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
