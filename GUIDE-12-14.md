# Cache capacity and answer quality in vLLM

Studies 12 to 14 used the same [Qwen3-30B-A3B-Instruct-2507 checkpoint](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) with unchanged BF16 weights. Each server ran on one NVIDIA RTX PRO 6000 Blackwell 96 GB with vLLM 0.1.dev26393+gf247de72b, Triton attention and a 16 GiB cache budget.

The mixed policies stored both keys and values in INT8 in 40 layers. Each head and token had separate FP32 scales. Eight layers retained BF16. New tokens followed the same policy. This differs from earlier studies that appended BF16 tokens to a compressed prompt.

## 12. Concurrent requests

At 32,768 input tokens and eight concurrent requests, the scheduler ran all eight decodes together under Guided. BF16 reached five. Each request generated 128 tokens. Guided sustained all eight for 70 scheduler steps in each of two passes without preemption.

| Measure | BF16 | Guided |
| --- | ---: | ---: |
| Bytes per stored token | 98,304 | 58,624 |
| Usable token slots across requests | 174,720 | 292,992 |
| Output tokens per second including prompt processing | 25.90 | 21.27 |

Storage per token fell 40.36%. Throughput fell 17.9% at this load. Pool both passes by dividing total generated tokens by total wall time. One 32-token block is reserved on each server. The separate retrieval and extended-generation tasks yielded 0 of 20 exact answers for BF16 and 1 of 20 for Guided. Those low scores preclude a useful claim about quality.

[Layer measurements](studies/12-14/12-layer-views.csv) · [Scheduler steps](studies/12-14/12-scheduler.csv) · [Load trials](studies/12-14/12-load.csv) · [Seven load settings](studies/12-14/12-throughput.csv) · [Quality grades](studies/12-14/12-quality.csv)

## 13. Synthetic documents and expert routing

[Compare the five policies offline](studies/12-14/13-compare.html) · [1,920 held-out grades](studies/12-14/13-grades.csv)

The test used 384 synthetic documents with one question each, after excluding 16 pilots. The four mixed policies differed in their choice of eight protected layers. Layer numbering starts at zero.

| Policy | Selection rule | Layer indices in BF16 | Correct at 8,192 | Correct at 32,768 |
| --- | --- | --- | ---: | ---: |
| BF16 | Reference | All | 153/192 | 150/192 |
| Guided | Change in selected experts | 1, 3, 5, 7, 16, 18, 29, 30 | 148/192 | 148/192 |
| Fixed | Uniform spacing | 3, 9, 15, 21, 27, 33, 39, 45 | 151/192 | 151/192 |
| Output | Change in answer probabilities | 3, 5, 13, 14, 16, 17, 18, 23 | 149/192 | 149/192 |
| Joint | Equal weight for output and expert changes | 0, 3, 5, 8, 14, 16, 17, 18 | 150/192 | 152/192 |

The primary comparison required Guided to stay within ±5 points of BF16 at both lengths and BF16 to score at least 116/192 at each length. At 8K, the 90% interval for Guided minus BF16 was [-6.99, +0.04] points. At 32K it was [-3.98, +1.18]. Only the second length met the margin. Joint recovered five answers and lost one against Output, with 378 ties and an exact one-sided paired p-value of 0.1094. A benefit from router calibration remains unproven.

## 14. Public reading tests

[Explore scores by source, task and length](studies/12-14/14-compare.html) · [2,266 paired outcomes](studies/12-14/14-grades.csv)

The full [QuALITY validation split in SCROLLS](https://huggingface.co/datasets/tau/scrolls/tree/927b875150ac8f02262ddd3b078d33a9debc935b) contributed 2,086 questions on 115 articles. The selected [LongBench v2 subset](https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9) contributed 180 questions on 179 texts. Each document receives equal weight after averaging its question grades.

| Comparison | BF16 | Fixed | Change in points |
| --- | ---: | ---: | ---: |
| QuALITY | 84.92% | 85.00% | +0.08 |
| LongBench v2 | 43.85% | 44.41% | +0.56 |
| Combined | 59.92% | 60.29% | +0.37 |

The combined 90% interval of [-3.14, +4.10] points met the ±5-point margin and BF16 cleared the 50% minimum. Grouping overlapping texts left 287 units and an interval of [-3.21, +4.20]. Neither test established ±1 point. Across questions, Fixed gained 19 correct answers and lost 17. On the 64 inputs above 32,768 tokens, BF16 scored 31 and Fixed scored 30. The results describe these reading tasks, with one server per configuration and possible overlap with pretraining.

## Recompute the published comparisons

From the repository root, run the verifier with Python 3.12 and its standard library.

~~~sh
python3 -B verify_12_14.py
~~~

The verifier reconstructs capacity and throughput, checks scheduler traces, recomputes paired estimates and compares both viewers with the published grades. It operates on item grades and measured server counters. It cannot regenerate responses or independently regrade hidden source material. Item references use the first 16 hexadecimal digits of SHA-256. The viewers run locally after download.

For each paired unit let d be candidate accuracy minus reference accuracy on a scale from -1 to 1. For n independent units, define `U(s) = 125 × [1 - (0.05 × product(1 + s × 0.8 × d))^(1/n)]`, taking the product over all units. The marginal interval in percentage points runs from -U(+1) to U(-1). Each bound inverts a one-sided test at 5%. Dependence across similar templates or documents can weaken coverage.

Stephane LEOPOLD and AI assisted
