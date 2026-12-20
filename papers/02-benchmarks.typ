#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ A paired evaluation of five language models \ on RTX PRO 6000 Blackwell],
  short: [One Key per Pair - Experimental Results],
  author: "Stephane LEOPOLD",
  info: [Attention memory / Experimental results #h(7pt) Vol. II #h(7pt) 18 December 2026],
  abstract: [We measured how changing attention affects the answers of frozen language models. On 64 held-out questions shared by four models, a one-layer pair selector scored 136 out of 256 against 138 for native attention. A fixed alternating rule scored 139. With five modified layers, the selector scored 135 and the alternating rule 132. The direction of the difference depends on depth. The implementation kept the native cache throughout.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

= Study design
The three GPU campaigns used NVIDIA RTX PRO 6000 Blackwell Server Edition cards with 96 GB of advertised memory. Each model ran on a single card. The four final jobs ran concurrently on separate devices. Model revisions are pinned in the accompanying dataset.

#study-table(4, 1, [A setting is a model and an attention configuration. The first two campaigns share their 16 prompts. Repeated generations across settings are paired observations.],
[Campaign],[Questions],[Settings],[Generations],
[1   Qwen4 pilot],[16],[7],[112],
[2   Four-model sweep],[16],[256],[4,096],
[3   Held-out comparison],[64],[48],[3,072],
[*Total*],[*80 distinct*],[*311*],[*7,280*])

== Scoring rule
The two sets contain equal numbers of arithmetic, Python execution, logic and locker-code lookup questions. The original prompts are in French. Greedy decoding stops at 12 tokens. An answer earns one point if the trimmed text equals the expected integer, the model stops normally and the intervention is numerically valid. Truncation counts as failure even if the answer starts with the right number.

#study-note[Unit of analysis.][The held-out set comprises 64 questions. Each appears on four models. The 256 model-question pairs are useful for counting changes but share question content.]

= From a bounded stream to Qwen4
The synthetic control uses four sequences of 422 arrivals in dimension four. Keys and queries lie on a grid with step $1/16$, with squared norms at most $386/256$. An FP64 oracle reads the same realized prefix as the FP32 affine method, including on both feedback streams.

Let $p_t$ be the exact vector of softmax probabilities and $V_t$ the matrix of values. At each prefix we compare the Euclidean output error to $422^(-1/8) norm(p_t)_2 norm(V_t)_F$. All 1,688 checks passed. The largest error-to-tolerance ratios were 0.997734 for the boundary sequence and 0.494114 and 0.384875 for the two feedback streams. The zero-value stream returned zero exactly. Median update plus read times on the first feedback stream were 94.73 µs for R040 and 37.95 µs for direct softmax.

== Qwen4-35B-A3B-FP8
The pilot used vLLM with ten softmax attention layers at zero-based indices 3, 7, ..., 39. The other thirty linear layers remained untouched. The intervention replaced the output before projection. The model weights were frozen.

#study-table(5, 2, [A tie in the first-layer comparison hides one corrected answer and one new error. Identical token sequences include the stop token when present.],
[Setting],[Correct /16],[Gains],[Losses],[Same tokens],
[Native],[11],[0],[0],[16],
[Dense FP32],[10],[0],[1],[12],
[R040, first],[11],[1],[1],[11],
[R040, first five],[3],[0],[8],[3],
[R040, all ten],[0],[0],[11],[0],
[R040, last],[10],[0],[1],[13],
[10% R040, all ten],[9],[0],[2],[8])

== Memory and time on layer 3
At 363 tokens, the affine state occupied 528,388 bytes against 743,424 bytes for the BF16 key-value payload. Its median isolated read took 109.73 µs against 21.51 µs for SDPA. The test excluded state construction and used 21 alternating series of 40 reads after warm-up. The smaller representation took 5.10 times as long to read.

= Layer selection on the pilot set
We then tested every individual layer of four additional checkpoints with PyTorch SDPA and Transformers. We used BF16 for Qwen3 and Mistral and the Red Hat dynamic FP8 checkpoint for Llama. The single-layer sweep covered 232 indices. Each model had six additional settings, including native and dense FP32 controls.

#study-table(6, 3, [Scores are out of 16. The lowest index among ties was frozen for the next campaign. The five-layer test there includes that layer and the four preceding it.],
[Model],[Layers],[Native],[Dense],[Best R040],[Index],
[Qwen3-32B],[64],[9],[9],[9],[47],
[Mistral Small 24B],[40],[8],[8],[4],[35],
[Llama 3.3 70B FP8],[80],[9],[10],[11],[68],
[Qwen3-30B-A3B],[48],[10],[10],[12],[18])

*The winner on the pilot set can be misleading.* The best Llama layer gained two answers. On the new questions, R040 at the same index lost two. The two-answer gain for Qwen3-30B-A3B fell to one. The selection step favors high pilot scores even when a change has no stable benefit.

== First five layers and full replacement
Both raw and guarded R040 scored zero out of 64 when applied to the first five layers or all layers. Native attention scored 36 and retrieved all 16 locker codes. Both five-layer affine variants retrieved zero. These first five layers differ from the selected windows in Table 5.

== Longer prefixes
Each cell gives the median R040 read time divided by the median SDPA read time at layer zero. Timing used 11 alternating series after five warm-ups. Each series averaged 12 reads with the state already built.

#study-table(6, 4, [Read-time ratios above one favor SDPA. These prefixes came from one sequence. The measurements do not establish question-answering performance at 8,192 tokens.],
[Model],[128],[422],[1,024],[4,096],[8,192],
[Qwen3-32B],[6.96],[5.39],[5.37],[5.10],[4.09],
[Mistral Small 24B],[6.88],[5.37],[5.29],[4.99],[4.13],
[Llama 3.3 70B FP8],[7.03],[5.41],[5.37],[5.06],[4.15],
[Qwen3-30B-A3B],[6.99],[5.23],[5.24],[5.08],[4.21])

= Held-out results
Each model answered the same 64 new questions under twelve conditions. The alternating control keeps the first then the second key in successive pairs. Both R058 and R059 select signs using empirical query probes. R059 normalizes each test separately. The denominator-only control preserves the original numerator.

#study-table(6, 5, [Model order follows Table 3. The first seven interventions below native change one selected layer. The final four change five consecutive layers. Totals are out of 256.],
[Condition],[Q32],[M24],[L70],[Q30],[Total],
[Native],[37],[26],[37],[38],[*138*],
[Dense FP32],[38],[25],[37],[37],[137],
[Alternating],[38],[26],[37],[38],[139],
[R058],[35],[25],[36],[38],[134],
[*R059*],[36],[26],[36],[38],[*136*],
[Denominator only],[29],[26],[37],[38],[130],
[R040],[35],[13],[35],[39],[122],
[10% R040],[37],[22],[37],[38],[134],
[Dense FP32, five],[38],[26],[37],[38],[139],
[Alternating, five],[33],[25],[37],[37],[132],
[R058, five],[36],[26],[36],[37],[135],
[*R059, five*],[35],[25],[37],[38],[*135*])

== What changed on individual questions?
One-layer R059 kept 241 of 256 token sequences identical. It corrected one answer and spoiled three. The other eleven changes preserved the binary grade. Mistral kept exactly the same 26 successful answers. The normalized rule changed 9,732 of the 87,872 pair decisions relative to R058, changing 12 generated sequences.

#study-table(5, 6, [Each category contains 16 questions evaluated on four models. Native, alternating and both pair selectors reached the lookup ceiling. This task cannot distinguish them at the ceiling.],
[Condition],[Arithmetic],[Python],[Logic],[Lookup],
[Native],[25],[13],[36],[64],
[R059],[23],[14],[35],[64],
[R059, five],[21],[14],[36],[64])

= Paired uncertainty
For question $i$ and model $m$, let $Y_(i m)^A$ indicate success in condition $A$. We aggregate differences over the four models before comparing settings, defining $D_i=sum_m (Y_(i m)^A-Y_(i m)^B)$. Under an assumption of independent sign symmetry across questions, a two-sided reference probability is

$ p=2^(-64) sum_(s in {-1,+1}^64) bold(1) { abs(sum_i s_i D_i) >= abs(sum_i D_i) }. $

The verification script builds the exact distribution recursively. Each step adds the multiplicities at offsets $+D_i$ and $-D_i$. This exploratory calculation preserves model dependence within each question. Shared question templates and the absence of random sampling limit inference beyond this set.

#study-table(5, 7, [Wins and losses count model-question pairs. The reference distribution flips whole question groups. The comparisons are descriptive and unadjusted for multiplicity.],
[R059 versus],[Gained],[Lost],[Net],[Two-sided $p$],
[Native, one layer],[1],[3],[-2],[0.6250],
[Alternating, one],[1],[4],[-3],[0.3750],
[R058, one],[3],[1],[+2],[0.5000],
[Native, five layers],[3],[6],[-3],[0.5625],
[Alternating, five],[9],[6],[+3],[0.6133],
[R058, five],[4],[4],[0],[1.0000])

== Interpretation
The advantage over the alternating rule changes sign between depths. At five layers the three-answer margin consists of nine gains and six losses. The measurements support neither superiority nor equivalence. A dedicated noninferiority study would need a prespecified tolerance and a larger, independently sampled test set.

#study-note[Numerical control.][Dense FP32 alone changed the total from 138 to 137 at one layer and to 139 at five. A difference of a single answer can arise even when every key remains visible.]

= Storage and execution
The selector sets half the multipliers in complete blocks to zero. At the end of prefill, 39.8% to 43.6% of unpadded input positions per modified KV head are eligible for removal. The prototype still retains the complete native cache and evaluates dense scores.

#study-table(5, 8, [Eligible fraction equals 16 times the number of blocks divided by total input tokens. Peaks are whole-run PyTorch allocation observations, without a separate compressed-cache run.],
[Model],[Blocks],[Input tokens],[Eligible],[Peak GiB],
[Qwen3-32B],[186],[7,258],[41.0%],[62.04],
[Mistral Small 24B],[174],[6,996],[39.8%],[44.61],
[Llama 3.3 70B FP8],[238],[8,729],[43.6%],[68.98],
[Qwen3-30B-A3B],[177],[7,002],[40.4%],[57.62])

#colbreak()
== Separate CPU diagnostic
Two earlier Phi 3.5 Mini Instruct Q4_0 prefills in llama.cpp supplied 73 and 354 tokens across 32 layers. The FP64 replay compared R040 to causal softmax on captured activations. Of 67,108,864 causal weights, 36,762,819 were negative. Of 437,248 head-position rows, 191,005 had a nonpositive denominator. This CPU diagnostic contributes no generations or GPU timings to Table 1.

== What would establish a practical gain?
A direct test must compact the retained key-value pairs, release the discarded storage and carry the multiplicities into decoding. The control must use the same checkpoint, precision, prompts and batch schedule. A fair comparison would rotate execution order, separate prefill and decode, and report peak allocation, latency and elapsed time per correct answer across repeated runs.

The observed R059 wall times include Python instrumentation, variable answer lengths and fixed run order. They are available per batch. These timings cannot establish faster inference or a reduction in allocated memory.

#study-detail[*Data and methods* #h(4pt) LEOPOLD, S. (2026). #emph[One Key per Pair], Vol. I, §§ 2–5. See the #link("https://huggingface.co/datasets/StephaneGSL/attention-memory-benchmark")[public benchmark dataset] for the 311 settings, trial outcomes, timings and model revisions.]
#study-credit()
