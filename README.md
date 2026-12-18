# One Key per Pair

**If a language model reads a long list of locker codes, how much of that list can it forget and still find the right one?**

We tried a simple rule. Take two neighboring entries in the model's attention memory, keep one and give it twice the weight. Repeat the experiment with different ways of choosing which entry to keep.

On the new questions, our selector, **R059**, got all 64 locker-code lookups right across four models. So did a rule that just alternates left and right. Arithmetic, Python and logic made the differences easier to see.

[Read the math](papers/01-mathematics.pdf) · [See the experiments](papers/02-benchmarks.pdf) · [Browse all 311 settings](data/scores.csv) · [Verify the numbers](GUIDE.md)

## How much did the answers change?

| Model | Native | Alternate, 1 layer | R059, 1 layer | Alternate, 5 layers | R059, 5 layers |
|---|---:|---:|---:|---:|---:|
| Qwen3-32B | 37 | 38 | 36 | 33 | 35 |
| Mistral Small 24B | 26 | 26 | 26 | 25 | 25 |
| Llama 3.3 70B FP8 | 37 | 37 | 36 | 37 | 37 |
| Qwen3-30B-A3B | 38 | 38 | 38 | 37 | 38 |
| **Correct out of 256** | **138** | **139** | **136** | **132** | **135** |

Each model answered the same 64 new questions. A correct answer had to be the requested integer and stop within 12 tokens. All original prompts were in French. [English translations](data/questions.csv) are included for readers.

![Correct answers gained and lost against native attention for three methods at two depths](assets/paired-results.png)

At five layers, R059 beat the alternating rule on nine model-question pairs and lost on six. On one layer the alternating rule led by three. We need a larger test to know whether either choice has a consistent advantage.

## Did it actually save GPU memory?

**That remains unmeasured.** At the end of each prompt, 39.8% to 43.6% of positions in the selected layer carried zero weight. For this experiment we kept the full cache so we could compare against the original. The next test is to remove those positions from storage, then measure allocated memory and decoding speed on the same workload.

The earlier affine method, R040, shows why both measurements matter. On Qwen4 at 363 tokens, its state used 28.9% fewer bytes than the original key-value tensors, yet reading it took 5.1 times as long.

## All three experiments

| Study | What we measured | Generations |
|---|---|---:|
| Qwen4-35B-A3B-FP8 | Seven settings and a separate numerical check on 1,688 synthetic prefixes | 112 |
| Four-model layer sweep | 232 individual layers plus 24 controls and multi-layer settings | 4,096 |
| Held-out comparison | Twelve settings per model, including the normalized and unnormalized pair selectors | 3,072 |
| **Five GPU models** | **80 distinct questions across two sets** | **7,280** |

All model generations ran on NVIDIA RTX PRO 6000 Blackwell 96 GB cards. The first two experiments used the same 16 pilot questions. A separate [Phi 3.5 Mini CPU diagnostic](annexes/phi35.json) covers 64 layer measurements and contributes no generations to the table.

- [Trial outcomes](data/trials.csv), [batch timings](data/timings.csv) and [checkpoint revisions](annexes/models.json)
- [Data guide and offline checks](GUIDE.md), including ten finite mathematical checks
- [Research software](methods/) and [measurement records](annexes/)

## Citation and reuse

**Stephane LEOPOLD (2026). _One Key per Pair: Attention Memory Benchmark_. Version 1.0.0.** [Hugging Face dataset](https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark) · [BibTeX](CITATION.bib) · [CITATION.cff](CITATION.cff)

The papers, figures and protected dataset content are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Stephane LEOPOLD when sharing covered material and indicate changes. The [research software terms](LICENSE) require citation when publishing results produced with the supplied software.

Stephane LEOPOLD and AI assisted
