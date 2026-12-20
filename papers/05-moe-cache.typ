#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ Router-guided cache precision on Qwen3-30B-A3B],
  short: [One Key per Pair - Router-guided KV storage on Qwen3],
  author: "Stephane LEOPOLD",
  info: [Mixture of experts / Controlled experiment #h(7pt) Vol. V #h(7pt) 19 December 2026],
  abstract: [We tested whether a mixture-of-experts model can preserve answers while using fewer bits for its attention memory. The model read the full prompt using its original attention. We then stored key and value vectors in INT8 in 40 of 48 layers. The remaining eight layers used BF16. Every position was retained. The model parameters and expert router were unchanged.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

= Does it preserve the answers?
#study-table(6, 1, [Correct responses on identical prompts. Native uses BF16 throughout. Fixed and Guided spend the same number of bytes, protecting eight evenly spaced or router-selected layers respectively. The final column counts Guided sequences matching Native token for token.],
[Prompt],[Trials],[Native],[Fixed],[Guided],[Same IDs],
[Short],[64],[38],[38],[38],[63],
[8,192],[8],[5],[5],[5],[7],
[32,736],[8],[5],[5],[5],[8])

#study-note[Main result.][At 32,736 tokens, Guided reduced cache storage by 41.02%. Native scored 5/8, Fixed 5/8 and Guided 5/8. Guided changed total throughput by -3.06% and decoding throughput by -5.74%.]

Both compressed policies preserved the correctness of all 80 responses, including all 48 correct answers. Each changed two sequences that were already wrong, one on the short logic test and one on the 8,192-token subtraction problem.

== Why preserve the original prompt computation?
In the earlier trial with every layer modified, discarding one entry per eligible pair reduced Qwen3-30B-A3B's short score from 38 to 21 out of 64. On eight long questions it reduced the score from five to zero at both lengths. The new design computes each layer's native attention output before converting its cache. Across all three configurations, the full next-token logits following the prompt matched byte for byte in 24 of 24 batches.

We tested the same 64 short problems and eight original inventory questions, repeating the latter at both lengths. Free generation used greedy decoding with a 12-token cap and required a normal stop and an exact integer answer. Correct counts on these repeated tasks cannot establish general equivalence.

#study-detail[Experiment 6  /  One NVIDIA RTX PRO 6000 Blackwell 96 GB. Qwen3-30B-A3B-Instruct-2507, BF16 weights. Revision #text(size:7.7pt, raw("0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe")).]

= Selecting eight protected layers
Each layer chooses eight of 128 experts per token. To measure how strongly cache precision affects this choice, we used separate calibration passages with four 256-token and four 2,048-token prefixes. Each had 24 fixed continuation steps.

During the native run, we computed a second attention output at each layer using the INT8 prefix and the same query, residual and BF16 tail. We passed that output through the original projection, residual addition, normalization and router. Only the original output continued to the next layer. This isolates the local change from the effect of altered decisions upstream.

For layer $ell$, let $A_(ell,i)$ and $B_(ell,i)$ be the two sets of eight selected experts. With $m=192$ observations per layer, the measured sensitivity is
$ r_ell = frac(1,m) sum_(i=1)^m bb(1) [A_(ell,i) != B_(ell,i)]. $
We ranked layers by this rate. Ties used the mean half-L1 distance between the two normalized weight vectors aligned over all 128 experts, then the lower layer index. We froze the layer choices before scoring.

#study-table(2, 2, [Zero-based layer indices in the 48-layer model. Only stored prompt keys and values change precision. New tokens enter the cache in BF16.],
[Configuration],[Layers kept in BF16],
[Fixed],[3, 9, 15, 21, 27, 33, 39, 45],
[Guided],[1, 3, 5, 7, 16, 18, 29, 30])

== Did the calibration transfer to the measured tasks?
#study-table(5, 3, [Changed sets count the fraction of token and layer observations where at least one expert differed from Native. Retained slots give mean intersection size divided by eight. The diagnostic used six matched continuation steps on each prompt, outside the timing measurements.],
[Prompt],[Fixed changes],[Guided changes],[Fixed slots],[Guided slots],
[Short],[19.60%],[18.68%],[97.49%],[97.61%],
[8,192],[21.44%],[22.31%],[97.22%],[97.07%],
[32,736],[24.18%],[24.00%],[96.73%],[96.67%])

Across 23,040 matched routing decisions, Fixed changed 4,663 expert sets and Guided changed 4,510. The two cache policies produced the same correctness outcome on 80 of 80 trials. An expert change alone does not establish an answer error.

#study-note[Layer sensitivity.][Layer 3 changed its expert set in 26 of the 192 calibration steps. The guided selection reduced the number of set changes on short prompts but increased it at 8,192 tokens. The comparison gives no clear quality advantage to either choice of layers.]

= Memory and throughput
A 128-component vector occupies 256 bytes in BF16, or 130 bytes as 128 signed INT8 codes and one FP16 scale. Before allowing for a four-byte pad length per sequence, the relative saving for $n$ prompt tokens and $s$ appended tokens is
$ R(n,s) = frac(40,48) (1-frac(130,256)) frac(n,n+s). $
This ratio decreases during generation because appended tokens retain their original precision. The measurements below include scale storage and the pad lengths.

#colbreak()
#study-table(6, 4, [Mean cache allocation per batch in MiB after prefill for Native and Guided, percent savings after prefill and at the final timed append, and maximum PyTorch allocation including weights in GiB. Fixed uses the same cache layout as Guided.],
[Prompt],[Native],[Guided],[Start],[End],[Peak N / G],
[Short],[87.8],[51.8],[41.02%],[37.49%],[57.31 / 57.24],
[8,192],[768.0],[453.0],[41.02%],[40.86%],[58.79 / 58.48],
[32,736],[3069.0],[1810.2],[41.02%],[40.98%],[64.43 / 63.20])

#study-table(6, 5, [Decode rate in tokens per second. Rate changes compare with Native. Total time includes prefill, cache conversion and one fixed continuation. Wins count batches with a lower total time out of eight. Each total uses one synchronized prefill and the median of three matched replay times.],
[Prompt],[Cache],[Rate],[Decode],[Total],[Wins],
[Short],[Fixed],[93.75],[-2.64%],[-2.72%],[0],
[Short],[Guided],[94.04],[-2.33%],[-2.50%],[0],
[8,192],[Fixed],[12.29],[-6.13%],[-5.21%],[0],
[8,192],[Guided],[12.29],[-6.08%],[-5.16%],[0],
[32,736],[Fixed],[12.27],[-5.71%],[-2.94%],[0],
[32,736],[Guided],[12.26],[-5.74%],[-3.06%],[0])

The timing workload used eight short prompts with 11 appended tokens per row, or one long prompt with 31 appends. We varied configuration order by batch. The fixed continuation repeated prompt suffix tokens to hold the work constant. Answer scoring and router diagnostics ran separately. Time for one-off selection of the protected layers is excluded.

== Practical trade-off
At 32,736 tokens, the cache fell from 3.00 to 1.77 GiB, while peak memory fell from 64.43 to 63.20 GiB. Native attention finished the combined workload faster in all 24 batches. These measurements apply to one checkpoint, one GPU and short continuations.

#study-detail[Reference  /  S. LEOPOLD (2026), #emph[One Key per Pair], Vol. IV, Physical compression of every attention layer at long context. The companion archive includes the protocol, pinned revisions, code, observed outputs and a verification script.]
#study-credit()
