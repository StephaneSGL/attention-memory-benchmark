# One Key per Pair

**Can a language model keep just one entry from each pair in its memory and still get the answer right?**

We tried it on four models. For each eligible pair, we kept one entry and doubled its weight. We did this in five layers, removed the unused entries from GPU memory and asked each model the same 64 questions.

The models got **138 out of 256 answers right**, exactly the same total as the original models. Three answers improved and three got worse. The shorter cache saved memory after the models read the prompts. The full run took longer on every model.

[Read the new paper](papers/03-physical-kv-cache.pdf) · [Compare the measurements](data/cache_comparison.csv) · [Explore all 331 settings](data/scores.csv) · [Verify the results](GUIDE.md)

![Five-layer packing saved 2.68% to 4.83% of the whole cache. Combined throughput fell 1.99% to 4.07% versus native attention.](assets/physical-cache.png)

## Where did the memory go?

Take Llama 70B. The five layers we changed used **42.83% less space** for keys and values. The model has 80 layers, so that saved **2.68% of its entire key-value cache**. Across batches of eight prompts, PyTorch reported 9.51 MiB less live memory on average once the prompt had been read.

Peak memory tells a different story. The prototype builds the full cache first, then packs it. By then the run has already reached its peak. On Qwen3-32B, peak allocation was 223.61 MiB higher than on the original model. The same peak occurred when we ran the selection rule without removing entries.

| Five modified layers | KV space saved in those layers | Peak increase vs. native | Decoding rate vs. native | Overall throughput vs. native |
|---|---:|---:|---:|---:|
| Qwen3-32B | 38.95% | 223.61 MiB | -0.15% | -2.15% |
| Mistral Small 24B | 38.60% | 0.27 MiB | -0.30% | -3.13% |
| Llama 3.3 70B FP8 | 42.83% | 0.26 MiB | -1.43% | -1.99% |
| Qwen3-30B-A3B | 39.00% | 0.14 MiB | -1.10% | -4.07% |

These are short prompts of 59 to 224 tokens, with up to 12 generated tokens. We replayed the same continuation six times per setting and compared paired times. Overall throughput includes prompt processing, cache preparation and decoding. Longer contexts remain untested with physical packing.

## Which answers changed?

We used two controls. **Native** is the model's usual attention. **Full** uses the R059 selection rule but leaves the discarded entries in memory with zero weight. **Packed** runs the same rule and physically removes them.

| Correct out of 64 | Native | Full, 1 layer | Packed, 1 layer | Full, 5 layers | Packed, 5 layers |
|---|---:|---:|---:|---:|---:|
| Qwen3-32B | 37 | 36 | 36 | 37 | 37 |
| Mistral Small 24B | 26 | 26 | 26 | 25 | 26 |
| Llama 3.3 70B FP8 | 37 | 36 | 36 | 37 | 37 |
| Qwen3-30B-A3B | 38 | 38 | 38 | 38 | 38 |
| **Total out of 256** | **138** | **136** | **136** | **137** | **138** |

With five modified layers, packing preserved 254 of 256 token sequences compared with Full. Both changes were on Mistral arithmetic questions. One was about how long a 90 Wh battery can power a 12 W load. Packing turned that answer from incorrect to correct. The other answer stayed wrong.

Compared with Native, 222 of 256 sequences stayed identical. All 64 locker-code lookups succeeded in both settings. The small test set and repeated questions limit what we can conclude about accuracy elsewhere.

## Four experiments, three papers

| Campaign | Question | Settings | Graded generations |
|---|---|---:|---:|
| 1 · Qwen4-35B-A3B-FP8 | Can a fixed-size affine summary replace softmax? | 7 | 112 |
| 2 · Four-model sweep | Which of 232 individual layers tolerate that change? | 256 | 4,096 |
| 3 · Pair selection | Can a model still answer correctly when we mask one key per pair? | 48 | 3,072 |
| 4 · Physical packing | Does removing those entries save memory or time? | 20 | 1,280 |
| **Total** | **Five GPU models and 80 distinct questions** | **331** | **8,560** |

All four campaigns ran on NVIDIA RTX PRO 6000 Blackwell 96 GB cards. Campaigns 1 and 2 share 16 pilot questions. Campaigns 3 and 4 share the other 64. The 960 timing replays are separate from the graded generations. The [Phi 3.5 Mini CPU diagnostic](annexes/phi35.json) and the 1,688 synthetic prefix checks are separate as well.

1. [Mathematical analysis](papers/01-mathematics.pdf) derives the error bound and shows why preserving the sum of attention weights can still give a wrong answer.
2. [Model experiments](papers/02-benchmarks.pdf) covers the original three campaigns, including the affine method and a simple alternating rule.
3. [Physical KV cache compaction](papers/03-physical-kv-cache.pdf) measures the live cache, peak memory, decoding speed and answer changes.

### Why did the earlier five-layer result change?

Campaign 3 scored **135/256** with R059. It multiplied probabilities after softmax. Campaign 4 adds a log weight before softmax, which is equivalent in exact arithmetic. Floating-point rounding can change the next token. The full-cache score with that implementation was **137/256**. Comparing **137 with 138** isolates the storage change in this experiment.

![Campaign 3 only. Correct answers gained and lost against native attention under three selection rules.](assets/paired-results.png)

## Data and reproduction

- [Questions and English translations](data/questions.csv) · [Scored trials](data/trials.csv) · [Free-generation timings](data/timings.csv)
- [Physical cache comparisons](data/cache_comparison.csv) · [Matched sequences](data/cache_pairs.csv) · [All timed replays](data/cache_replays.csv)
- [Reproduction guide](GUIDE.md) · [Model revisions](annexes/models.json) · [Research code](methods/) · [Release history](CHANGELOG.md)

## Citation and reuse

**Stephane LEOPOLD (2026). _One Key per Pair: Attention Memory Benchmark_. Version 1.1.0.** [Hugging Face dataset](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark) · [BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

The papers, figures and protected dataset content are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Stephane LEOPOLD when sharing covered material and indicate changes. The [research software terms](LICENSE) require citation when publishing results produced with the supplied software.

Stephane LEOPOLD and AI assisted
