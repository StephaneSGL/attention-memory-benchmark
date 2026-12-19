# Do expert choices predict answer quality?

On the 34,982 questions in Study 10, adding an expert-selection criterion brought routing closer to the original model. It reduced disagreements about which experts to use by **10.20%**. The resulting policy answered **seven fewer questions** correctly than calibration based on output probabilities alone.

All three studies used [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) with unchanged BF16 weights on RTX PRO 6000 Blackwell 96 GB. The custom reader stores 40 prompt layers in INT8 with FP16 scales, keeps eight in BF16 and appends new tokens in BF16. Fixed protects every sixth layer starting at index 3. Guided protects layers 1, 3, 5, 7, 16, 18, 29 and 30. The later vLLM experiments use a different serving path.

## Study 9. Guided versus Fixed

The model scored the next valid answer letter after a fixed prefix. The highest logit won, with ties going to the first option in display order. A gain means only Guided selected the correct answer.

| Split | Questions | BF16 correct | Fixed correct | Guided correct | Gains / losses | Exact two-sided p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU-Pro test | 12,032 | 6,664 | 6,652 | 6,664 | 38 / 26 | 0.1686 |
| MMLU test | 14,042 | 11,173 | 11,181 | 11,186 | 22 / 17 | 0.5224 |
| MMLU excluding shared stems | 7,434 | 6,309 | 6,311 | 6,311 | 7 / 7 | 1.0000 |

Guided gained 0.100 percentage points on MMLU-Pro, the primary split. Its approximate 95% interval, clustered by normalized question text, was [-0.031, +0.230]. The study did not establish superiority. The exact McNemar test assumes independent discordant pairs. The two suites share 6,512 normalized question texts. The third row is a subset of the second. Combining them would count some evidence twice.

[Protocol](studies/09-11/protocol-9.md) · [Paired records](studies/09-11/choices-9.csv) · [Full results](studies/09-11/summary-9.json) · [Exploratory equivalence margins](studies/09-11/sensitivity-9.json)

## Study 10. Five policies on the same questions

| Evaluation | Questions | BF16 | Fixed | Guided | Output | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HellaSwag validation | 10,042 | 9,035 | 9,032 | 9,031 | 9,035 | 9,030 |
| SWAG regular validation | 20,006 | 15,985 | 15,977 | 15,976 | 15,975 | 15,975 |
| RACE test | 4,934 | 4,524 | 4,519 | 4,521 | 4,525 | 4,523 |
| Combined | 34,982 | 29,544 | 29,528 | 29,528 | 29,535 | 29,528 |

Guided gained 52 answers and lost 68 relative to BF16. Its difference of -0.046 percentage points had a paired 90% interval of [-0.099, +0.007], inside the prespecified ±0.25-point margin. Each question counts once in the mean. The uncertainty calculation groups linked sources and duplicate text into 12,767 clusters. This result applies to direct-choice accuracy on this mix.

Output ranked layers by changes in answer probabilities. Joint added the rank of changes in expert sets. Both used the same 32 separate calibration prompts. Across 3,358,272 expert-set comparisons, Output differed from BF16 on 345,681 and Joint on 310,419. Joint gained 48 answers and lost 55 relative to Output. The 95% interval for the accuracy change was [-0.076, +0.036] points. Neither routing superiority criterion passed.

[Protocol](studies/09-11/protocol-10.md) · [Paired records](studies/09-11/choices-10.csv) · [Results and layer measurements](studies/09-11/summary-10.json) · [Routing analysis](studies/09-11/routing-10.json)

## Study 11. What happens when BF16 gets the same graph optimization?

The optimized Guided path combined projection graphs with a pre-bound INT8 reader and reusable buffers. Each rate compares the same work, including prefill and cache conversion, before one-time setup. The uncertainty intervals use the eight underlying inventory prompts as paired units.

| Prompt tokens | Comparator | Combined throughput change | 95% Fieller interval |
| ---: | --- | ---: | ---: |
| 32,736 | BF16 | +9.00% | +8.90% to +9.10% |
| 32,736 | BF16 with projection graphs | -0.30% | -0.38% to -0.22% |
| 32,736 | Previous Guided | +12.23% | +12.05% to +12.41% |
| 8,192 | BF16 | +16.96% | +16.43% to +17.49% |
| 8,192 | BF16 with projection graphs | -0.38% | -0.97% to +0.22% |
| 8,192 | Previous Guided | +22.46% | +21.90% to +23.02% |

A small deficit remained at 32,736 tokens against graph-optimized BF16. The experiment used batch size one, two rounds at 32,736 tokens and one at 8,192. Each row has one prefill and three fixed 31-step continuation times. The analysis uses the median continuation time and sums elapsed times by prompt. The 96 rows are repeated timings of eight cases. The optimized path saved 41.02% of prompt KV bytes at 32,736 tokens and 40.98% after 31 appends. These rates apply only to this reader and workload.

[Protocol](studies/09-11/protocol-11.md) · [Timing records](studies/09-11/timings-11.csv) · [All comparisons, including setup](studies/09-11/summary-11.json)

## Earlier observations revisited

- Study 6 attributed 145.16 ms of the 157.00 ms combined gap at 32,736 tokens to decoding under the earlier Guided implementation. [Paired latency records](studies/09-11/timings-6.csv) · [Analysis](studies/09-11/baseline-6.json)
- Study 7 compared Guided with Fixed on ARC-Challenge and GSM8K. Strict scoring gave 31 gains and 29 losses. Accepting the first answer despite additional text or a cutoff yielded 10 gains and 12 losses. [Format analysis](studies/09-11/reanalysis.json) · [Routing diagnostic](studies/09-11/routing.json)

## Reproduce the analysis

From the repository root, run the following command using standard Python 3.11 or later.

~~~sh
python3 -B verify_9_11.py
~~~

The script recomputes paired statistics from the numeric records, checks the calibration ranks and timing controls, and reuses the Study 7 tables in the data directory. It requires no network connection or GPU. Source hashes inside the analyses identify the original input artifacts. The release checksum list covers the public files.

Each choice row records correctness, ties, negative log probability and changed expert sets out of 96. Stem and source numbers link matching records within a study. A response group is a local equality label assigned in policy order and reset for every question. Zero means the same choice as BF16. The tables omit the original choices, source text, answer keys and token sequences. They support statistical replay from recorded grades. Regrading raw logits and rerunning inference require the original experiment inputs.

Stephane LEOPOLD and AI assisted
