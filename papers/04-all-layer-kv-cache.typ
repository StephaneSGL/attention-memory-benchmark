#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ Physical compression of every attention layer at long context],
  short: [One Key per Pair - All-layer KV cache measurements],
  author: "Stephane LEOPOLD",
  info: [Attention memory / Controlled experiment #h(7pt) Vol. IV #h(7pt) 19 December 2026],
  abstract: [We compared native attention with pair selection and physical cache compaction across all 232 layers of four language models. At 32,736 prompt tokens, the method removed 49.76% of the cache footprint, including its weighting metadata. The native models answered 20 of 32 questions correctly and the compressed models answered 5. Overall throughput fell by 15.1% to 26.7% on the longest workload.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

= The joint target
We required at least 40% less cache storage immediately after the prompt and after a fixed continuation, equal counts of correct answers, and no loss of either decoding or overall throughput. We assessed these conditions separately for each model and prompt length.

#study-table(compact:true, 5, 1, [Correct answers with native and packed attention, in that order. Each model saw 64 short questions and eight inventory questions at each longer length. The same eight tasks were used twice, with different amounts of intervening text.],
[Model],[Layers],[Short],[8,192],[32,736],
[Qwen3-32B],[64],[37 / 20],[6 / 1],[4 / 0],
[Mistral 24B],[40],[26 / 21],[6 / 2],[5 / 1],
[Llama 70B FP8],[80],[37 / 14],[6 / 3],[6 / 4],
[Qwen3-30B-A3B],[48],[38 / 21],[5 / 0],[5 / 0],
[*Total*],[232],[138 / 76],[23 / 6],[20 / 5])

#study-note[Result.][0 of 12 model and length combinations met every condition. The memory target was attainable at both long lengths. The original short-question score fell on every model.]

== Relation to the five-layer experiment
Volume III retained the aggregate score of 138/256 with five selected layers. Here the native runs reproduced 256 of 256 earlier token sequences. Changing every layer brought the short score to 76/256. On the 64 locker-code lookups alone, the score moved from 64 to 33.

== Why the selection rule matters
The rule retains one key and one value from each eligible pair and doubles its attention weight. This tests nearly 50% compression at long context. A policy tuned to exactly 40% would retain more entries and requires a separate experiment.

#study-detail[Experiment 5  /  One NVIDIA RTX PRO 6000 Blackwell 96 GB per checkpoint. Inference only. Frozen model revisions and question text are included in the companion data.]

= Physical storage and peak allocation
For a prompt of length $n$, the algorithm protects the first four tokens and any unfinished block. It removes 16 items from each eligible block of 32. For unpadded input, the number of retained positions per head equals
$ w(n) = n - 16 floor((n - 5) / 32). $
Let $L$ be the layer count, $g$ the number of key-value heads per layer and $d=128$ the head dimension. With two bytes per scalar and both keys and values, the native payload occupies $4 L g d n$ bytes. At long context, the packed state after $s$ appends occupies
$ B(s) = 4 L g d (w(n) + s) + 2 L g (w(n) + 32). $
The last term stores the attention bias. The 32 extra slots accommodate subsequent tokens. New tokens enter the cache at full precision without further compression.

#study-table(compact:true, 6, 2, [At 32,736 prompt tokens, cache figures include bias. Live saving is the reduction in mean allocated memory after prefill relative to each arm's starting level. Peaks are maxima across eight runs including weights, prefill and the first timed decode. All columns are in GiB.],
[Model],[Native #linebreak() KV],[Packed #linebreak() KV],[Live #linebreak() saving],[Peak, #linebreak() native],[Peak, #linebreak() packed],
[Qwen3-32B],[7.99],[4.02],[3.98],[75.00],[71.02],
[Mistral 24B],[5.00],[2.51],[2.49],[56.19],[53.71],
[Llama 70B FP8],[9.99],[5.02],[4.97],[91.97],[86.99],
[Qwen3-30B-A3B],[3.00],[1.51],[1.49],[64.43],[62.94])

== The effect of context length
#study-table(compact:true, 4, 3, [Percentage reduction in total cache bytes immediately after prefill and after the timed continuation. Short batches use eight prompts and 11 appends. Single-prompt long runs use 31 appends. The comparison sums storage over matched batches before taking the ratio.],
[Model],[Short],[8,192 tokens],[32,736 tokens],
[Qwen3-32B],[38.26 / 35.07],[49.61 / 49.42],[49.76 / 49.71],
[Mistral 24B],[37.91 / 34.63],[49.61 / 49.42],[49.76 / 49.71],
[Llama 70B FP8],[42.21 / 39.21],[49.61 / 49.42],[49.76 / 49.71],
[Qwen3-30B-A3B],[38.31 / 35.01],[49.61 / 49.42],[49.76 / 49.71])

The short batches use the maximum retained length among their eight rows and four bytes per bias. Longer prompts amortize the protected prefix and the final incomplete block. Cache savings do not shrink the checkpoint or change the number of parameters.

#study-note[Llama 70B.][At 32,736 tokens, the cache fell from 9.99 to 5.02 GiB. Peak allocation fell by 4.97 GiB, or 5.4% of the original peak.]

= Throughput under matched inputs
The compressed model packs selected entries inside each layer as it reads the prompt. We then replay the same suffix of the prompt in both arms. This fixes the work even when generated answers have different lengths. Alternating the execution order gives each arm four first positions in every group of eight batches.

#study-table(compact:true, 7, 4, [Native and packed give decode tokens per second, including all batch rows. Decode and Total show throughput changes relative to native. Total charges the full prefill, including selection and packing, plus one decode. Wins count paired batches with faster total time out of eight.],
[Model],[Tokens],[Native],[Packed],[Decode],[Total],[Wins],
[Qwen3-32B],[Short],[150.4],[153.0],[+1.7%],[-17.0%],[0],
[Qwen3-32B],[8,192],[18.2],[15.2],[-16.6%],[-16.2%],[0],
[Qwen3-32B],[32,736],[15.3],[8.9],[-41.9%],[-24.2%],[0],
[Mistral 24B],[Short],[222.5],[226.1],[+1.6%],[-13.3%],[0],
[Mistral 24B],[8,192],[27.7],[23.1],[-16.7%],[-13.9%],[0],
[Mistral 24B],[32,736],[23.0],[13.8],[-39.8%],[-19.8%],[0],
[Llama 70B FP8],[Short],[66.7],[63.2],[-5.4%],[-12.4%],[0],
[Llama 70B FP8],[8,192],[8.8],[8.7],[-1.4%],[-6.3%],[0],
[Llama 70B FP8],[32,736],[8.7],[6.2],[-28.5%],[-15.1%],[0],
[Qwen3-30B-A3B],[Short],[99.1],[94.3],[-4.9%],[-19.8%],[0],
[Qwen3-30B-A3B],[8,192],[13.3],[13.3],[-0.4%],[-5.4%],[0],
[Qwen3-30B-A3B],[32,736],[13.3],[9.5],[-28.3%],[-26.7%],[0])

#study-note[Timing result.][Across all 96 paired batches, native attention completed the combined workload faster. Short-prompt decoding alone improved slightly for Qwen3-32B and Mistral.]

== Timing and numerical controls
We synchronized the GPU at each phase boundary. For each batch we took the median of three fixed decode times. For either phase or their sum, the percentage change in throughput is
$ Delta = 100 (frac(sum_i t_(i, "native"), sum_i t_(i, "packed")) - 1). $
Each prefill was timed once. The repeated decodes reused the cache after restoring the prompt prefix.

At long context the implementation uses tiled causal attention with BF16 inputs and FP32 accumulation. The packed decoder adds the log multiplicity in BF16. The short implementation retains the earlier FP32 weighted reader. Timings include these implementation choices. They cannot establish a lower bound for all possible compressed readers.

= Which answers changed?
We graded greedy generation from the original prompt state after removing the timed suffix. A correct answer had to stop normally within 12 tokens and match the requested integer after trimming surrounding whitespace. The long probes require a six-digit answer. On 52 of the 69 short questions that changed from correct to incorrect, the very first generated token differed. The divergence was already present before decoding read the packed cache.

#study-table(compact:true, 7, 5, [Pooled counts across four checkpoints. Gains and losses compare correctness on the same input. Equal IDs means every generated token, including the end marker where present, matched the native sequence.],
[Prompt],[Trials],[Native],[Packed],[Gains],[Losses],[Equal IDs],
[Short],[256],[138],[76],[7],[69],[90],
[8,192],[32],[23],[6],[0],[17],[6],
[32,736],[32],[20],[5],[0],[15],[6])

== A retrieval test
At 8,192 tokens, Mistral had to retrieve the lot number for station LIN-92 from the beginning of the inventory. The native model returned 624893. The compressed model returned 624899. Both answers had the correct format. The final digit changed the result.

#study-table(compact:true, 3, 6, [Each cell reports native and packed scores across two questions and four models. The same facts appeared at both lengths. The middle records were placed within 12 tokens of the prompt midpoint.],
[Task],[8,192 tokens],[32,736 tokens],
[Distant lookup],[8 / 1],[8 / 2],
[Middle lookup],[8 / 2],[7 / 2],
[Cross-record arithmetic],[0 / 0],[0 / 0],
[Local control],[7 / 3],[5 / 1])

== Scope of the result
Neither arm solved any of the cross-record arithmetic questions. Those items therefore provide no evidence that either implementation can preserve the required calculations.

The models share the same small question sets. Repeating a task at a new length does not yield an independent sample. The study tests a fixed pairing rule on short answers. It does not establish a quality threshold for milder compression or for extended generation.

#study-detail[Reference  /  S. LEOPOLD (2026), #emph[One Key per Pair], Vol. III, #link("https://github.com/StephaneSGL/attention-memory-benchmark/releases/tag/v1.1.0")[Physical KV cache compaction].]
#study-credit()
