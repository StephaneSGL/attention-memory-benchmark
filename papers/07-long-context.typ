#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ A 131,072-token prompt and a growing cache],
  short: [One Key per Pair - A 131,072-token prompt and a growing cache],
  author: "Stephane LEOPOLD",
  info: [Long context / Storage and inference #h(7pt) Vol. VII #h(7pt) 19 December 2026],
  abstract: [We tested two ways to store a long prompt on Qwen3-30B-A3B-Instruct-2507. Both kept every position and used signed eight-bit integers in 40 of the 48 attention layers. The remaining layers retained BF16 precision. We measured eight retrieval and arithmetic cases, then followed a separate response for 4,096 cache updates on an NVIDIA RTX PRO 6000 Blackwell 96 GB.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

= What changed at 128K?
#study-table(5, 1, [The input length is exactly 131,072 tokens per question. Matching sequences include the stop token when present. Gains and losses refer to a change in correctness relative to Native.],
[Cache],[Correct],[Same sequence],[Gains],[Losses],
[Native],[4/8],[8/8],[0],[0],
[Fixed],[4/8],[8/8],[0],[0],
[Guided],[4/8],[8/8],[0],[0])

#study-note[Memory budget.][All three policies matched on every inventory response, including the four errors. The prompt cache fell from 12.00 to 7.08 GiB. Both policies saved the same 4.92 GiB after 4,096 updates. As a fraction of the growing cache, the saving fell from 41.02% to 39.77%.]

== Experimental design
We kept the checkpoint and the expert router unchanged. Native used BF16 throughout. Fixed kept every sixth layer in BF16, starting at index 3. Guided used the eight layers identified in Volume V. The short answer test included two distant lookups, two middle lookups, two operations on records and two local lookups. Each generated answer had to stop within twelve tokens and match the six-digit reference.

We used one unpadded prompt at a time. Each layer computed full causal attention on the original keys and values before any conversion. All three policies processed the expert feed-forward network in slices of 16,384 tokens. The next-token logits after prefill matched byte for byte across all three policies on 9 of nine prompts.

= A storage law for a growing cache
For one token and one layer, four key heads and four value heads each store a vector of 128 components. In BF16, each component costs two bytes. In the mixed cache the compressed vectors each cost 128 bytes and a two-byte scale. Let $n$ denote the prompt length and $t$ the number of subsequent appends. For a single sequence the BF16 and mixed cache sizes, in bytes, are
$ B_0(n,t) &= 48 dot 8 dot 128 dot 2 (n+t) = 98304(n+t), \
  B_1(n,t) &= (8 dot 2048 + 40 dot 8 dot 130)n \
           &quad + 98304t + 4. $
The four extra bytes store the padding length. The absolute saving depends only on the prefix. The relative saving satisfies
$ S(n,t) = 1 - frac(B_1(n,t),B_0(n,t)) = (40320n-4)/(98304(n+t)). $

#figure(
  storage-plot(
  (0, 41.01562496895591),
  (256, 40.93567248363631),
  (512, 40.856031097481385),
  (768, 40.77669899826297),
  (1024, 40.69767438780122),
  (1280, 40.61895548182868),
  (1536, 40.54054050985604),
  (1792, 40.46242771503936),
  (2048, 40.384615354048904),
  (2304, 40.3071016969394),
  (2560, 40.22988502702189),
  (2816, 40.152963640736964),
  (3072, 40.07633584752944),
  (3328, 39.99999996972462),
  (3584, 39.92395434240576),
  (3840, 39.848197313293035),
  (4096, 39.772727242623915),
),
  caption: [Storage savings relative to BF16. The curve follows equation (2). Points are live tensor storage readings from the Guided run. Fixed uses the same byte layout.],
)

== When does the saving cross 40%?
At $n=131072$, the inequality $S(n,t) >= 0.4$ holds for integer $t$ up to 3,327. At 3,328 updates the four bytes of metadata put the result just below 40%, even though the displayed value rounds to 40.00%. To retain a 40% saving through 4,096 updates, the cache would have to release at least 30,198,993 additional bytes. At 40,320 bytes saved per converted token, this would require converting 749 appended tokens in the same 40 layers. That gap is 28.80 MiB. This calculation assumes no extra buffers. We did not test that conversion.

= Throughput and the extended response
#study-table(6, 2, [Aggregate appends per second over eight prompts. Each replay feeds the same final 31 prompt tokens under all policies, then restores the prompt for a separate free answer. Overall rate includes prefill. Peak is the maximum live allocation reported by PyTorch during the timed intervals.],
[Cache],[Decode],[Change],[Overall],[Change],[Peak (GiB)],
[Native],[11.40],[+0.00%],[1.136],[+0.00%],[75.25],
[Fixed],[11.89],[+4.32%],[1.140],[+0.37%],[70.45],
[Guided],[11.88],[+4.16%],[1.140],[+0.38%],[70.45])

A synchronized timer measured each interval once per case. The decode rate divides 248 appends by the sum of decode times. The overall rate adds all eight prompt times to that denominator. Guided took less time than Native on 8 of eight decode intervals and 8 of eight total intervals. Both measurements exclude model loading, calibration and answer grading.

#colbreak()
== A sequence of numbered lines
The ninth prompt asked for one integer per line from 0001 to 2000, always with four digits. The complete reference takes 9,999 tokens. We compared the generated prefix with the reference at 256-token intervals, allowing an unfinished last line only if its characters were correct.

#study-table(6, 3, [Rates count appended tokens per second. Each row describes a single trajectory after the same 131,072-token input. Prefix counts consecutive correct lines from the start. Matches counts correctly positioned lines anywhere in the output. The timer includes each cache update, including the last one.],
[Cache],[Free tokens],[Prefix],[Matches],[Decode/s],[Overall/s],
[Native],[4,096],[819],[819],[11.28],[10.56],
[Fixed],[4,096],[819],[819],[11.87],[11.08],
[Guided],[4,096],[819],[819],[11.82],[11.04])

All three policies produced exactly the same 4,096 tokens under greedy decoding. Total time fell from 387.80 seconds for Native to 369.76 for Fixed and 371.06 for Guided. Overall throughput rose by 4.88% and 4.51%, respectively.

== Limits of the comparison
One structured sequence measures whether this model can sustain a predictable output. Longer prose, reasoning and multiple simultaneous requests can behave differently. The eight inventory questions repeat the tasks from Volume V at a new length. They provide no independent estimate of general answer quality. The 1.30-second gap between Fixed and Guided on the single trajectory is too small to rank the two policies reliably.

#study-credit()
