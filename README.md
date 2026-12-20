# One Key per Pair

**Study 16** · [White PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget.pdf) · [Black PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget-black.pdf) · [Methods](GUIDE-16.md) · [Figures](FIGURES.md)

**Study 15** · [White PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/15-reading-and-writing.pdf) · [Black PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/15-reading-and-writing-black.pdf) · [Figures](FIGURES.md)

[All 19 papers and reports in white and black](PAPERS.md) · Mobile index · [White](reading-list/index.pdf) · [Black](reading-list/index-black.pdf)

**Can a language model remember a long document with less GPU memory and still answer questions about it?**

On Qwen3-30B-A3B-Instruct-2507, we reduced the memory used to store each token in the attention cache by **40.36%**. The model kept its original weights. On 4,883 short reading questions, accuracy stayed within **one percentage point** of the original. For longer documents, the answer depends on what you ask the model to do.

[Compare 48 writing samples](studies/15/writing.html) · [Reproduce the results](GUIDE.md) · [GitHub](https://github.com/StephaneSGL/attention-memory-benchmark) · [Hugging Face](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/study-15-black.png">
  <img src="assets/study-15.png" alt="KV cache storage fell from 98,304 to 58,624 bytes per token. Only the short reading interval fits entirely inside the one-point margin.">
</picture>

[Figure on white](assets/study-15.png) · [Figure on black](assets/study-15-black.png)

## What changes on a GPU?

When the model reads a document, it keeps a record of each token so it can refer back to it. This record is called the *key-value cache*, or *KV cache*. Dropping entries saved memory but cost too many correct answers. We got better results by keeping every position and using fewer bits to store it.

In our latest vLLM test, **Fixed** stored keys and values in INT8 on 40 layers. Eight evenly spaced layers kept the original BF16 precision. On an RTX PRO 6000 Blackwell 96 GB, the same 16 GiB cache budget then held **292,992 token slots instead of 174,720** across requests. The 40.36% saving applies to the KV bytes per token. Total GPU memory also includes model weights and working buffers.

## How close were the answers?

| Study 15 reading test | Original BF16 | Fixed | Change in points | 95% interval | What the test supports |
|---|---:|---:|---:|---:|---|
| 1,389 short passages | 92.50% | 92.34% | -0.16 | [-0.57, +0.23] | Within ±1 point |
| 160 assembled files over 32K tokens | 85.16% | 85.16% | 0.00 | [-3.005, +3.005] | Within ±5 points |

Each passage or file counts equally. We used 640 of the short questions again in files of 33,260 to 41,667 tokens. Both configurations answered 545 correctly. Fixed gained seven answers and lost seven. With 160 files, the uncertainty is too wide to establish the one-point claim. The earlier test on natural documents ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/14-real-documents.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/14-real-documents-black.pdf)) remains a separate comparison.

**Writing revealed a different problem.** Both configurations finished all 48 original writing tasks. In short reply 20, Fixed invented opening hours and a supervision rule. Two blinded AI readers flagged material factual problems in 7 of 24 short BF16 replies and 11 of 24 Fixed replies. This small sample cannot establish a change in writing quality. In a separate test on 12 long documents, each configuration met the combined requirements for choice, supporting excerpts, layout and length on just one document.

[Reading and writing methods](GUIDE-15.md) · [Scores by question](studies/15/short.csv) · [Long files](studies/15/packet.csv) · [Long answers after long inputs](studies/15/supplement.csv)

## Does it run faster?

Speed depends on the engine and workload. In Study 12 ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/12-concurrent-serving.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/12-concurrent-serving-black.pdf)), the router-guided cache let vLLM decode eight 32K requests at once, compared with five for BF16. At eight requests, throughput including prompt processing fell **17.9%**. Study 11 ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/10-11-accuracy-and-speed.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/10-11-accuracy-and-speed-black.pdf)) used a custom reader. Its optimized path gained 9.00% at 32K against plain BF16 and trailed BF16 by 0.30% when both paths used the same projection graphs. Study 15 measured answer quality and cache capacity.

In [Study 16](GUIDE-16.md) ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget-black.pdf)), the same Qwen3 model ran on two RTX PRO 2000 GPUs with **512 MiB of KV cache per GPU**. A fixed mix of eight BF16 and forty INT8 layers sustained four concurrent decodes. Uniform INT8 and FP8 sustained five. With five clients, FP8 delivered 6.67% more output tokens per second than the mixture. The 60 paired synthetic cases did not establish a quality winner. This run used expert offloading and a fixed layer list.

[Results](studies/16-results.json) · [Numerical evidence](studies/16-evidence.zip) · [Offline verification](verify_16.py)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/study-16-black.png">
  <img src="assets/study-16.png" alt="Five requests need 645 blocks. The fixed mixture supplies 572 blocks and each uniform cache supplies 661.">
</picture>

[Figure on white](assets/study-16.png) · [Figure on black](assets/study-16-black.png)

## Explore the experiments

Download the HTML comparisons and open them locally. Each file works offline.

| Study | Main question | Paper or comparison |
|---|---|---|
| 16 | Can the same cache budget admit a fifth request? | Paper ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget-black.pdf)) · [Results](studies/16-results.json) · [Verifier](verify_16.py) |
| 15 | How close are the scores, and can the model write a grounded answer? | Paper ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/15-reading-and-writing.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/15-reading-and-writing-black.pdf)) · [Writing](studies/15/writing.html) |
| 14 | Does the result extend to QuALITY and LongBench v2? | Paper ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/14-real-documents.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/14-real-documents-black.pdf)) · [Paired grades](studies/12-14/14-compare.html) |
| 13 | How well does the model use records at 8K and 32K? | Paper ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/13-long-context-quality.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/13-long-context-quality-black.pdf)) · [Paired grades](studies/12-14/13-compare.html) |
| 12 | How many requests can one GPU serve together? | Server measurements ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/12-concurrent-serving.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/12-concurrent-serving-black.pdf)) |
| 10 and 11 | How close are five policies on 34,982 questions, and how much do projection graphs matter? | Accuracy and speed ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/10-11-accuracy-and-speed.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/10-11-accuracy-and-speed-black.pdf)) |
| 9 | Does expert routing improve MMLU-Pro or MMLU scores? | Answer choice ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/09-choice-quality.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/09-choice-quality-black.pdf)) |

Better preservation of expert choices did not establish an improvement in answer quality. Three research notes examine the routing criterion ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/note-10-router-calibration.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/note-10-router-calibration-black.pdf)), the scoring format ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/note-07-response-format.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/note-07-response-format-black.pdf)) and the cost of decoding ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/note-06-09-accuracy-speed-audit.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/note-06-09-accuracy-speed-audit-black.pdf)).

[Choice and timing data](GUIDE-9-11.md) · [Serving and long-context data](GUIDE-12-14.md) · [Reading and writing data](GUIDE-15.md) · [Release history](CHANGELOG.md)

## Earlier work on five models

| Study | Finding | Evidence |
|---|---|---|
| 1. Affine summary | At 363 tokens on Qwen4, R040 used 28.9% fewer bytes but took 5.1 times as long to read. | Mathematics ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/01-mathematics.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/01-mathematics-black.pdf)) |
| 2. Individual layers | We tested each of 232 attention layers in four models. | Model experiments ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/02-benchmarks.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/02-benchmarks-black.pdf)) |
| 3. One key per pair | Across four models, R059 scored 135/256 against 138/256 for native attention. | [Earlier scores](data/scores.csv) |
| 4. Packing five layers | The same total score of 138/256 hid three gains and three losses. | Physical storage ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/03-physical-kv-cache.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/03-physical-kv-cache-black.pdf)) |
| 5. Packing every layer | At 32,736 tokens, the four models went from 20/32 correct to 5/32. | All-layer tests ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/04-all-layer-kv-cache.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/04-all-layer-kv-cache-black.pdf)) |
| 6. Mixed precision | Qwen3 retained 48/80 correct. At 32,736 tokens, Guided saved 40.98% after 31 steps and overall throughput fell 3.06%. | Calibration ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/05-moe-cache.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/05-moe-cache-black.pdf)) |
| 7. Independent evaluation | Six policies answered 2,491 questions each, with expert choices recorded on matched inputs. | Independent tests ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/06-independent-tests.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/06-independent-tests-black.pdf)) |
| 8. Long context | We followed cache storage and speed for 4,096 updates after a 131,072-token prompt. | Long context ([white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/07-long-context.pdf) · [black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/07-long-context-black.pdf)) |

The first eight studies include 24,413 graded generations. Later studies also report direct answer choices, repeated timing trials and multiple questions per document. The [release history](CHANGELOG.md) lists these units separately.

[Research code](methods/) · [Five-layer results](GUIDE-4.md) · [Mixed precision](GUIDE-5-6.md) · [Independent tests and 128K](GUIDE-7-8.md) · [Model revisions](annexes/models.json)

## Citation and reuse

For the new comparison, cite Stephane LEOPOLD (2026), *One Key per Pair, Study 16. Mixed and Uniform KV Caches at a Fixed Memory Budget*, 20 December 2026. [White edition](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget.pdf) · [Black edition](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget-black.pdf)

**Stephane LEOPOLD (2026). _One Key per Pair: Attention Memory Benchmark_. Version 1.4.0.** [BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

The papers, figures and protected dataset content are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Stephane LEOPOLD when sharing covered material and indicate changes. The [software terms](LICENSE) require citation when publishing results produced with the supplied research software.

Stephane LEOPOLD and AI assisted
