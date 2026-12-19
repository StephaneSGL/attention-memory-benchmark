# One Key per Pair

**Can a language model use 40% less memory for its KV cache and still give the same answers at the same speed?**

When you give a model a long document, it keeps a working memory of what it has read. Engineers call this the *KV cache*. We tried cutting it in half by dropping entries. That cost us too many correct answers. We got better results by keeping every position and using fewer bits to store it.

On **Qwen3-30B-A3B**, a 131,072-token prompt took **7.08 GiB** of cache instead of **12.00 GiB**. That freed **4.92 GiB** on one RTX PRO 6000 Blackwell. The model weights stayed the same size. We hit the 40% target on eight short answers at this length. We narrowly missed it on the long response.

[Independent tests](papers/06-independent-tests.pdf) · [128K experiment](papers/07-long-context.pdf) · [Reproduce the results](GUIDE.md) · [Download the release](https://github.com/StephaneSGL/attention-memory-benchmark/releases/tag/v1.2.0)

## Does the saving last?

Every new token goes into the cache at full precision. The number of bytes saved stays constant, but it becomes a smaller share of the total. After 4,096 appends, the cache used **7.45 GiB instead of 12.38 GiB**. That is **39.77% less**, just short of the target.

![The percentage saved falls from 41.02% at the end of the prompt to 39.77% after 4,096 appends.](assets/long-storage.png)

We compared the original cache (**Native**) with two versions that keep eight layers at full precision and compress the other forty. **Fixed** spaces those eight layers evenly. **Guided** chooses layers where compression most often changed which experts the model used during calibration.

| Cache at 128K | Correct | Same output as Native | 31-step decode, tokens/s | Prompt + 31 steps, mean | 4,096-step decode, tokens/s |
|---|---:|---:|---:|---:|---:|
| Native | 4/8 | 8/8 | 11.40 | 27.294 s | 11.28 |
| Fixed | 4/8 | 8/8 | 11.89 | 27.193 s | 11.87 |
| Guided | 4/8 | 8/8 | 11.88 | 27.191 s | 11.82 |

The first four columns of measurements cover eight inventory questions. All three versions made the same four mistakes. We timed the same 31 tokens under each policy and scored answers separately. Guided changed decoding throughput by **+4.16%**. Including prompt processing, the change was **+0.38%**. The highest PyTorch allocation fell from 75.25 to 70.45 GiB.

The last column comes from one separate task. We asked for a numbered list, one line at a time. All three versions generated exactly the same 4,096 tokens, including 819 complete, correctly numbered lines. Including the prompt, Native took 387.80 seconds, Fixed 369.76 and Guided 371.06. Overall throughput rose **4.88% for Fixed** and **4.51% for Guided**. This checks a predictable sequence. It tells us little about long essays or multi-step reasoning.

## Did calibration help on other questions?

We ran the full [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test splits. Each response had twelve tokens to give just a letter or a number and stop. A second, exploratory check counted a correct first answer even if an explanation followed or the response ran out of space.

| Cache | ARC strict / 1,172 | GSM8K strict / 1,319 | ARC first answer | GSM8K first answer |
|---|---:|---:|---:|---:|
| Native | 374 | 542 | 1,110 | 542 |
| Fixed | 368 | 543 | 1,111 | 543 |
| Guided | 372 | 541 | 1,111 | 541 |

Guided gained **25** correct answers and lost **28** relative to Native on the strict test. It reproduced **2,371 of 2,491** native token sequences exactly. Calibration helped preserve the model's expert choices. Guided changed **11.45%** of expert sets, compared with **11.72%** for Fixed. The pooled reduction was 0.27 percentage points (approximate 95% interval from 0.09 to 0.44). That small routing benefit did not establish an accuracy gain. Guided got just two more answers right than Fixed, with 31 gains and 29 losses. On these short prompts, overall throughput was 1.37% below Native.

![Paired differences between Guided and two controls in the fraction of expert sets that changed.](assets/routing-effect.png)

The three random layer selections and the paired uncertainty estimates are in the [policy summaries](data/independent_summary.csv) and [paired comparisons](data/independent_pairs.csv). These are direct-answer tests on one model. They do not measure unrestricted reasoning or writing quality.

## How we got here

| Study | Finding | Evidence |
|---|---|---|
| 1. Affine summary | At 363 tokens on Qwen4, R040 used 28.9% fewer bytes but took 5.1 times as long to read. | [Mathematics](papers/01-mathematics.pdf) |
| 2. Individual layers | We tested each of 232 attention layers in four models. | [Model experiments](papers/02-benchmarks.pdf) |
| 3. One key per pair | Across four models, R059 scored 135/256 against 138/256 for native attention. | [Earlier scores](data/scores.csv) |
| 4. Packing five layers | The same total score of 138/256 hid three gains and three losses. | [Physical storage](papers/03-physical-kv-cache.pdf) |
| 5. Packing every layer | At 32,736 tokens, the four models went from 20/32 correct to 5/32. | [All-layer tests](papers/04-all-layer-kv-cache.pdf) |
| 6. Mixed precision | Qwen3 retained 48/80 correct. At 32,736 tokens, Guided saved 40.98% after 31 steps and overall throughput fell 3.06%. | [Calibration](papers/05-moe-cache.pdf) |
| 7. Independent evaluation | Six policies answered 2,491 questions each, with expert choices recorded on matched inputs. | [Independent tests](papers/06-independent-tests.pdf) |
| 8. Long context | We followed cache storage and speed for 4,096 updates after a 131,072-token prompt. | [Long context](papers/07-long-context.pdf) |

The collection includes **24,413 graded generations** across eight studies and five models on NVIDIA RTX PRO 6000 Blackwell 96 GB cards. Repeated questions, timing replays and intermediate checkpoints are distinct from independent questions. [See the counts](CHANGELOG.md).

[Research code](methods/) · [Five-layer results](GUIDE-4.md) · [All layers and mixed precision](GUIDE-5-6.md) · [Independent and long-context tables](GUIDE-7-8.md) · [Model revisions](annexes/models.json)

## Citation and reuse

**Stephane LEOPOLD (2026). _One Key per Pair: Attention Memory Benchmark_. Version 1.2.0.** [Hugging Face dataset](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark) · [BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

The papers, figures and protected dataset content are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Stephane LEOPOLD when sharing covered material and indicate changes. The [research software terms](LICENSE) require citation when publishing results produced with the supplied software.

Stephane LEOPOLD and AI assisted
