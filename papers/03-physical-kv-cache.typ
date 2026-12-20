#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ Physical KV cache compaction on four Blackwell GPUs],
  short: [One Key per Pair - Physical KV Cache Compaction],
  author: "Stephane LEOPOLD",
  info: [Attention memory / Systems experiment #h(7pt) Vol. III #h(7pt) 19 December 2026],
  abstract: [We physically removed selected keys and values from a live language model cache. At five modified layers, the key-value payload across the model shrank by 2.68% to 4.83%. The reduction in live allocation after prefill amounted to 3.51 to 9.51 MiB per eight-prompt batch. Peak allocation did not fall. On all four five-layer runs, the mean packing overhead exceeded the decoding time saved.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

= What changed in memory?
We ran four private jobs concurrently, one per checkpoint, on NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB cards. Each model processed the same 64 questions in eight batches. R059 chooses one member of each eligible pair and doubles its weight. After prefill, a gather operation replaces the selected cache tensors with smaller allocations. The model retains absolute positions for future tokens.

#study-table(6, 1, [Five modified layers. The first two numeric columns give percentage reductions in selected and whole-cache KV storage. KV and Live are mean MiB saved per batch. Live includes metadata. Peak gives the increase in peak allocation versus native attention, in MiB.],
[Model],[Layer KV],[All KV],[KV MiB],[Live MiB],[Peak MiB],
[Qwen3-32B],[38.95%],[3.04%],[7.36],[7.26],[+223.61],
[Mistral 24B],[38.60%],[4.83%],[7.01],[6.91],[+0.27],
[Llama 70B FP8],[42.83%],[2.68%],[9.63],[9.51],[+0.26],
[Qwen3-30B-A3B],[39.00%],[4.06%],[3.56],[3.51],[+0.14])

== How long do the savings last?
#study-table(5, 2, [Allocated MiB saved versus native just after prefill at two depths, then after the final decode step for five layers. The last column reports the packed five-layer absolute PyTorch peak in GiB. Live differences subtract each run's initial allocation.],
[Model],[One layer],[Five layers],[End of decode],[Peak GiB],
[Qwen3-32B],[1.45],[7.26],[7.25],[62.037],
[Mistral 24B],[1.38],[6.91],[6.90],[44.603],
[Llama 70B FP8],[1.90],[9.51],[9.50],[68.979],
[Qwen3-30B-A3B],[0.70],[3.51],[3.50],[57.307])

#study-note[Why the peak persists.][The full prefix already exists when compaction starts. Smaller tensors help after that point. A smaller peak would require changing when the cache is created or released.]

= Decoding latency and packing cost
To isolate the effect of deleting entries, we compare two R059 readers. Both add the logarithm of each multiplicity to the FP32 attention scores. The control keeps a full cache and masks discarded entries. The compact reader physically removes them. Each pair of runs used identical selection maps.

For each of six rounds we replayed the same continuation recorded from the new native run, with the same stopping length for every condition. The batch order is fixed. Condition order rotates across batches and reverses in alternate rounds. The first token belongs to prefill.

#study-table(7, 3, [Decoding throughput change versus the full R059 reader. Low and high are extrema of the six paired wall-time changes. Faster counts positive rounds. CUDA reports the median based on GPU events. Sub-percent changes from one allocation require caution.],
[Model],[Depth],[Median],[Low],[High],[Faster],[CUDA],
[Qwen3-32B],[1],[-0.006%],[-0.017%],[+0.007%],[1/6],[-0.006%],
[Qwen3-32B],[5],[+0.054%],[+0.039%],[+0.073%],[6/6],[+0.054%],
[Mistral 24B],[1],[-0.014%],[-0.025%],[+0.008%],[1/6],[-0.014%],
[Mistral 24B],[5],[+0.026%],[-0.028%],[+0.095%],[4/6],[+0.026%],
[Llama 70B FP8],[1],[+0.208%],[-0.077%],[+0.631%],[5/6],[+0.208%],
[Llama 70B FP8],[5],[+0.165%],[+0.115%],[+0.223%],[6/6],[+0.165%],
[Qwen3-30B-A3B],[1],[-0.140%],[-0.268%],[+0.070%],[1/6],[-0.140%],
[Qwen3-30B-A3B],[5],[-0.211%],[-0.294%],[-0.064%],[0/6],[-0.211%])

== Comparison with native attention
#study-table(6, 4, [Five layers. Native and Packed give median replayed batch slots per second, including finished rows. Decode and Combined are median paired rate changes versus native. Combined includes prefill, cache preparation and decoding. Extra ms is the mean additional packing time per batch versus the full R059 control.],
[Model],[Native],[Packed],[Decode],[Combined],[Extra ms],
[Qwen3-32B],[151.5],[151.3],[-0.15%],[-2.15%],[+0.78],
[Mistral 24B],[224.1],[223.5],[-0.30%],[-3.13%],[+0.79],
[Llama 70B FP8],[70.6],[69.7],[-1.43%],[-1.99%],[+0.80],
[Qwen3-30B-A3B],[83.4],[82.5],[-1.10%],[-4.07%],[+0.83])

The ratio for a round is $100 (T_"reference"/T_"packed" - 1)$, where each $T$ sums the eight batch times. Medians of paired ratios need not equal ratios of medians. These timings include the Python intervention and numerical checks inside each model call. Native SDPA bypasses the custom reader.

#study-note[Operational limit.][There are 59 to 224 prompt tokens per row and at most 12 generated tokens. These results do not establish how the method behaves for long documents, continuous batching or a fused implementation.]

= Answer quality
We separately evaluated 1,280 free generations. Each model answered 64 French questions in five conditions. The answer had to be the requested integer with a normal stop. Timed replay predictions do not count as additional graded answers.

#study-table(6, 5, [Correct answers out of 64 per model. The number after each reader indicates the number of modified layers. The five-layer run uses the selected layer and its four predecessors.],
[Model],[Native],[Full 1],[Packed 1],[Full 5],[Packed 5],
[Qwen3-32B],[37],[36],[36],[37],[37],
[Mistral 24B],[26],[26],[26],[25],[26],
[Llama 70B FP8],[37],[36],[36],[37],[37],
[Qwen3-30B-A3B],[38],[38],[38],[38],[38],
[*Total*],[138],[136],[136],[137],[138])

#study-table(6, 6, [The first two columns count exact token-sequence matches between packed and full R059 at the same depth. The last three compare five-layer packing with native attention. Gains and losses refer to correctness.],
[Model],[One layer],[Five layers],[vs. native],[Gained],[Lost],
[Qwen3-32B],[64/64],[64/64],[47/64],[3],[3],
[Mistral 24B],[64/64],[62/64],[52/64],[0],[0],
[Llama 70B FP8],[64/64],[64/64],[62/64],[0],[0],
[Qwen3-30B-A3B],[64/64],[64/64],[61/64],[0],[0])

#colbreak()
== Where the differences arose
At one layer, packing preserved all 256 sequences relative to the full R059 reader. At five layers, two Mistral outputs changed. On the battery question the full reader answered 45 and the compact reader gave the correct 450 minutes. On the water-basin question both answers were incorrect. The selection maps matched, so these changes are consistent with differences in floating-point reduction order.

Compared directly with native attention, five-layer packing preserved 222 of 256 token sequences. Three answers became correct and three became incorrect. Equal aggregate accuracy therefore does not imply equivalent behavior.

== Relation to the earlier experiment
Volume II measured 135 correct answers with R059 across five layers. That implementation renormalized probabilities after softmax. This study applies the equivalent bias before softmax and measures 137 with the full reader, then 138 with packing. The matched full reader is the appropriate baseline for isolating the storage change.

#study-detail[Reference  /  S. LEOPOLD (2026), #emph[One Key per Pair], Vols. I and II. #link("https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark")[Original benchmark and model revisions].]
#study-credit()
