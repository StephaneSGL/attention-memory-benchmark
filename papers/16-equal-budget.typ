#import "style.typ": *
#import "16-figures.typ": capacity, latency
#show: paper.with(
  title: [One Key per Pair \ Mixed and Uniform KV Caches at a Fixed Memory Budget],
  short: [Mixed and Uniform KV Caches at a Fixed Memory Budget],
  author: "Stephane LEOPOLD",
  info: [Study 16 · 20 December 2026 · Two RTX PRO 2000 Blackwell GPUs · Qwen3-30B-A3B-Instruct-2507],
  abstract: [Can a server admit a fifth request by changing only the precision of its attention cache? We ran the same BF16 model in vLLM with 512 MiB of key-value storage per GPU. A fixed mix of eight BF16 and forty INT8 layers held 18,304 token positions. Uniform INT8 and FP8 each held 21,152. With five concurrent requests, each carrying 4,096 input tokens, the mixed cache sustained four simultaneous decodes. Both uniform caches sustained five. Aggregate throughput reached 1.772, 1.852 and 1.890 output tokens per second, respectively. FP8 reduced the 95th percentile of time to first visible text by 7.12 seconds relative to the mixture. On 60 paired synthetic retrieval cases, at most two decisions differed per comparison. These observations establish a capacity threshold on this workstation. The small retrieval sample and extensive expert transfers limit conclusions about quality and speed elsewhere.],
)
#show figure.where(kind: table): set figure.caption(position: top)
#let gh = "https://github.com/StephaneSGL/attention-memory-benchmark"
#let hf = "https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark"
#let qwen = "https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe/config.json"
#let engine = "https://docs.vllm.ai/en/latest/configuration/engine_args/"
#let xid = "https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html"

= Introduction

A server can save memory by storing most of its keys and values in eight bits. Keeping some layers at higher precision costs space. The operational question is when that cost prevents a request from joining a batch.

Earlier work in #link(gh + "/blob/main/GUIDE-12-14.md")[this series] compared a selective cache with a BF16 baseline. Here the alternatives are two uniform eight-bit caches. We keep the model, inputs, cache budget and serving engine fixed. The mixed policy uses a regular spacing of layers. This experiment does not evaluate a router-guided selection rule.

The workload places four requests below the capacity of all three caches. A fifth crosses the limit of one. We use block counts to predict the change, then test the prediction against the scheduler. Separately, we ask how often the three policies disagree on the same synthetic cases.

= Cache accounting

The #link(qwen)[model configuration] specifies 48 layers, four key-value heads per layer and 128 coordinates per head. Each head has a key and a value. One BF16 layer therefore stores $2 times 4 times 128 times 2 = 2048$ bytes per token across the two GPU ranks. At eight bits, each vector also needs a four-byte scale, giving $2 times 4 times (128+4) = 1056$ bytes.

Keeping a layer in BF16 adds 992 bytes per token. Eight such layers account for the entire 7,936-byte difference between the policies.

#colbreak()
== The price of eight BF16 layers

The mixed cache keeps layers 3, 9, 15, 21, 27, 33, 39 and 45 in BF16, counting from zero. All other layers use INT8. Each uniform cache applies its format to all 48 layers. Quantized layers use separate scales per token and head.

#figure(
  table(columns: (1fr,auto,auto,auto),align:(left,right,right,right),
    table.header([*Cache*],[*B/token*],[*Blocks*],[*Positions*]),
    [Mixed],[58,624],[572],[18,304],
    [INT8],[50,688],[661],[21,152],
    [FP8],[50,688],[661],[21,152],
  ),
  caption:[Cache geometry. Bytes span both ranks. Each rank holds the same set of logical blocks.],
)

For $b$ bytes per token, one 32-token block costs $32 b / 2$ bytes per GPU. Dividing the per-GPU budget by this cost and rounding down gives Table 1. The resulting gain in aggregate positions is 15.56%. We verified the allocated tensors on both GPUs and matched the token counts reported by vLLM.

The two ranks share each sequence. Their token counts cannot be added. The server limits any one sequence to 16,416 tokens. The additional positions matter when several sequences share the cache.

An all-BF16 cache would require 98,304 bytes per token. Relative to that arithmetic reference, the mixed layout saves 40.36% and the uniform layouts save 48.44%. We measured the three rows of Table 1. We did not time an all-BF16 cache.

#pagebreak()
#figure(capacity(),scope:"parent",placement:top,
  caption:[The admission threshold and the six repetitions at five clients. #emph[A.] A dashed line marks the 645 blocks needed by five complete requests. #emph[B.] Each point is one batch. Vertical offsets separate observations. The right-hand values divide all output tokens by the sum of the six batch durations.],
)

= Serving at the threshold

Each timed request contains 4,096 input tokens and generates exactly 16 more. The input fills 128 blocks. The first generated token that returns to the model needs another block, taking the total to 129. Four requests need 516 blocks and five need 645. The mixed cache is 73 blocks short of the latter. Both uniform caches have 16 blocks to spare.

We set the #link(engine)[vLLM cache budget] to 536,870,912 bytes per GPU. Whole blocks occupied 536,526,848 bytes under the mixed policy and 536,076,288 under either uniform policy. Rounding gave the mixture 440 KiB more storage per GPU, less than 0.09% of the budget. Every budget from 536,526,848 through 536,887,295 bytes gives the same three block counts.

== What the scheduler actually did

We counted requests on steps devoted entirely to decoding. A peak had to persist for at least two consecutive steps. In every five-client repetition the mixed cache reached four concurrent decodes for eight steps. The uniform caches reached five for six steps. No timed batch recorded a preemption or extra scheduled tokens.

All policies completed all five requests. A lower peak means that the requests spent different amounts of time waiting to advance. It does not mean that the fifth request failed.

We checked the work in each batch independently of the client clock. The first output token follows the prompt pass. A five-client batch therefore requires $5 times (4096 + 15) = 20555$ scheduled tokens. The scheduler recorded this count in each of the 18 five-client batches.

The counts also predict where the result could change. Holding the 16-token output fixed, five requests can each use up to 114 whole blocks in the mixed cache and 132 in either uniform cache. At a sufficiently short input length, the fifth request fits all three.

#colbreak()

== Timing protocol

The loopback client submitted batches of one, four or five requests. Each of the six possible orders occurred once per cache. Two warm-up batches comprising six requests per cache preceded timing. Six repetitions at each load produced 60 timed requests per policy. Prompt processing, waiting and transmission of the generated text are included.

#figure(
  table(columns:(auto,1fr,auto,auto,auto),align:(right,left,right,right,right),
    table.header([*Clients*],[*Cache*],[*Tok/s*],[*First*],[*End*]),
    [1],[Mixed],[1.586],[6.84],[10.16],
    [1],[INT8],[1.617],[6.75],[10.03],
    [1],[FP8],[1.621],[6.72],[10.02],
    [4],[Mixed],[1.794],[28.21],[35.95],
    [4],[INT8],[1.821],[27.85],[35.49],
    [4],[FP8],[1.829],[27.75],[35.38],
    [5],[Mixed],[1.772],[41.43],[45.28],
    [5],[INT8],[1.852],[34.92],[43.35],
    [5],[FP8],[1.890],[34.31],[42.44],
  ),
  caption:[Aggregate output tokens/s and 95th percentiles in seconds to first visible text and completion.],
)

We timed the first nonempty text fragment in the event stream. Percentiles use the nearest rank rounded up, pooling 6, 24 or 30 requests at each load. The one-client 95th percentile is therefore the slowest observation. Table 2 reports each value rounded directly from the measured duration.

With five clients, FP8 delivered 6.67% more throughput than the mixture and 2.05% more than INT8. INT8 gained 4.53% over the mixture. With one or four clients, the two uniform formats differed by less than 0.5%. Their five-client ranges were 1.831–1.864 for INT8 and 1.877–1.902 for FP8.

Going from four to five clients lowers aggregate throughput for the mixed cache. Both uniform caches gain throughput at that transition. The direction of the change agrees with the block-count prediction.

#pagebreak()
#figure(latency(),scope:"parent",placement:top,
  caption:[In each five-request batch, sort the five first-text times from earliest to latest. Each marker is the median at that rank across six batches. The ordering describes response times, independent of submission identity. The last marker is a median of six maxima and differs from the pooled 95th percentile in Table 2.],
)

= Who waits longer?

The early responses have similar timing. By the fourth response the mixed policy is ahead, at a median 28.17 s compared with 30.04 s for INT8 and 29.57 s for FP8. The ordering then reverses. The last response starts at 41.36 s with the mixture, 34.84 s with INT8 and 34.29 s with FP8.

The pooled median shifts by only 0.55 s between the mixture and FP8. The corresponding difference at the 95th percentile is 7.12 s. A single typical latency would hide most of the cost of admitting the fifth request. These measurements locate the delay in the batch. They do not isolate a particular attention kernel as its cause.

= Paired retrieval

We generated independent sets of identifiers and codes. A direct case links an identifier to a code. A two-link case requires an intermediate identifier among shuffled records. Each policy received the same 60 cases sequentially at temperature zero. We allowed 12 output tokens and compared the complete answer with the six target digits after trimming surrounding whitespace.

#figure(
  table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),
    table.header([*Input tokens*],[*Mixed*],[*INT8*],[*FP8*]),
    [1,024],[7/12],[7/12],[7/12],
    [4,096],[11/18],[10/18],[11/18],
    [8,192],[11/18],[11/18],[12/18],
    [16,384],[6/12],[6/12],[6/12],
    [*All cases*],[*35/60*],[*34/60*],[*36/60*],
  ),
  caption:[Exact matches on the same synthetic inputs. Each length contains equal numbers of both tasks.],
)

#colbreak()
== Disagreements are rare

All three policies solved all 30 direct cases. On two-link cases the scores were 5/30, 4/30 and 6/30 for the mixed, INT8 and FP8 caches. The mixture succeeded on one case missed by INT8. FP8 succeeded on one more case than the mixture and two more than INT8. No pair had a discordant case in the reverse direction.

The two-sided exact McNemar probabilities are 1.00 for the two comparisons involving the mixture and 0.50 for INT8 versus FP8. These exploratory comparisons cannot establish a quality advantage or equivalence. The direct task has a ceiling and the two-link task has very few successes.

== Position and ordering

#figure(
  table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),
    table.header([*Code position*],[*Mixed*],[*INT8*],[*FP8*]),
    [Early (7%)],[0/10],[0/10],[0/10],
    [Middle (49%)],[1/10],[1/10],[1/10],
    [Late (93%)],[4/10],[3/10],[5/10],
  ),
  caption:[Exploratory split of the 30 two-link cases by intended insertion position in the record list.],
)

The generator places the linking record near 72% when the code is early or central. When the code is late, the link appears near 24%. Only the last arrangement presents the two records in the order needed to follow the chain. Position, separation and order therefore vary together. A follow-up should cross these factors independently and include the full BF16 cache.

Five errors with the mixture, five with INT8 and six with FP8 used the full 12-token allowance. A truncated answer could affect the score. A separate trial examined the effect of requiring six digits, with incomplete coverage as described in Section 7.1.

#pagebreak()
= Implementation and checks

== Where the weights reside

The original BF16 checkpoint occupies 61,066,575,656 bytes in 16 files. Each layer has 128 experts and routes each token to eight. Two RTX PRO 2000 Blackwell GPUs execute the model with tensor parallelism of two. Their combined memory cannot hold the original checkpoint and the working buffers.

A local vLLM worker extension keeps expert matrices for 21 layers on the two compute GPUs, for 16 layers in 18 GiB on a Radeon RX 7900 XT and for 11 layers in 12.375 GiB of host memory. The Radeon provides storage. The two NVIDIA devices perform inference and retain the KV cache. A 576 MiB buffer on each compute GPU receives the selected expert weights.

This arrangement preserves the original model weights but moves substantial data over PCIe. End-to-end throughput on a system with all experts resident on its compute GPUs could differ materially.

An AMD Ryzen 9 9900X hosted the service. We used PyTorch 2.14.0+cu132 and a local vLLM build at revision #text(font:"DejaVu Sans Mono",size:8.4pt)[f9fbce215]. Triton handled attention and expert computation. Eager execution, disabled prefix caching, a 2,048-token scheduling budget per step and a five-sequence limit were common to all runs.

== Integrity and memory

The 16 file digests matched the pinned download metadata. We independently reconstructed the two tensor-parallel partitions of the offloaded expert matrices and compared 54 layer-rank digests per policy. A separate five-layer control with and without auxiliary storage produced identical digests of 56 output token IDs and the top five scores per step. That control covers the transfer path on five layers. We did not run a fully GPU-resident 48-layer reference.

#figure(
  table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),
    table.header([*Cache*],[*Before*],[*Group peak*],[*Min. avail.*]),
    [Mixed],[39.32],[21.00],[19.95],
    [INT8],[39.26],[21.00],[18.70],
    [FP8],[38.07],[20.00],[18.80],
  ),
  caption:[Host memory in GiB. Group peaks include cached file pages. Availability is Linux MemAvailable.],
)

The three runs recorded 97,499 host memory checks. None fell below the 12 GiB reserve. The longest gap was 77.13 ms. The isolated groups used no swap and recorded no out-of-memory kills. Total GPU memory sampled about every two seconds peaked at 15,432 and 15,429 MiB on the respective compute GPUs in all three runs.

#colbreak()
= Limits and interpretation

== A separate, incomplete control

After the main runs, an instrumented FP8 trial used 557,162,496 bytes per rank, a common multiple of both block sizes. It also constrained each answer to six digits. Thirty timing requests and 48 retrieval cases completed in saved batches. The 48 scores matched the original FP8 decisions case by case, with 30 successes and 18 failures.

A GPU management timeout and memory subsystem error interrupted the 16,384-token group. The driver reported #link(xid)[Xid 175 and 154] and requested a reset. Temperature and board power were unavailable for this incident. The evidence identifies neither a thermal cause nor a fault specific to FP8. We exclude these 78 records from every primary comparison. There is no three-way result at the second budget.

In this trial, CUDA events on the first GPU bracketed 48 attention calls per step. At one client the median sum of those intervals was 2.925 ms over 45 decode steps. The median whole step took 217.67 ms. The intervals omit much of the work outside attention and may include launch delays. The instrumentation adds synchronization. These timings cannot partition the main trials into compute and transfer costs.

== What can be generalized?

The three policies ran once each in the order mixed, INT8, FP8. Repeating batches within a run measures short-term variability. It cannot remove drift between runs. The public verifier enumerates 46,656 paired bootstrap resamples for each load. Those intervals describe variation within this experiment only.

The strongest result follows from geometry. In this workload, 645 blocks separate a batch that can fully decode together from one that must wait. Either uniform format clears that threshold. FP8 had the best observed aggregate rate at five clients. On the evidence here, the fixed mixture offers no demonstrated retrieval gain to offset the space it consumes. Other layer choices, sequence lengths and hardware remain open.

= Reproduction

The #link(gh + "/blob/main/GUIDE-16.md")[methods guide] records the checkpoint revision, engine build and batch order. The #link(hf + "/resolve/main/studies/16-evidence.zip")[numerical evidence] contains timings, scheduler traces, paired grades and memory observations. The #link(gh + "/blob/main/verify_16.py")[offline verifier] recomputes the tables and figure inputs without a GPU. All 360 primary requests used synthetic inputs totaling 2,027,520 tokens.

#block(above:10pt,stroke:(top:0.45pt+rule),inset:(top:6pt))[
  #set text(size:8.7pt,fill:muted)
  Stephane LEOPOLD · One Key per Pair · Study 16 \
  AI-assisted implementation and editing. Paper and figures licensed under #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0].
]
