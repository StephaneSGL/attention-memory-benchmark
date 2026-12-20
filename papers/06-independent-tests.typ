#import "style.typ": *
#import "first-seven.typ": *
#show: paper.with(
  title: [One Key per Pair \ Does router calibration help on independent questions?],
  short: [One Key per Pair - Testing router calibration on independent questions],
  author: "Stephane LEOPOLD",
  info: [Mixture of experts / Paired evaluation #h(7pt) Vol. VI #h(7pt) 19 December 2026],
  abstract: [We compared six cache policies on 2,491 questions excluded from calibration. We froze the layer selection from Volume V before evaluation and varied only the precision of the prompt cache. Each policy read the same two answer-prefix tokens through the cache under test. We measured the identity of the selected experts and scored the answer separately. Guided preserved more routing decisions than Fixed, with a net gain of two correct answers in 2,491 trials. The uncertainty on the answer difference includes zero.],
)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set text(size: 9.5pt)

= Accuracy on complete test splits
#study-table(5, 1, [Strict correct counts on 1,172 ARC-Challenge items and 1,319 GSM8K problems. Identical counts full generated token sequences that matched Native. Three independent rankings select the protected layers in R1, R2 and R3.],
[Cache],[ARC-Challenge],[GSM8K],[Total],[Identical],
[Native],[374],[542],[916],[2,491],
[Fixed],[368],[543],[911],[2,357],
[Guided],[372],[541],[913],[2,371],
[R1],[368],[538],[906],[2,372],
[R2],[365],[546],[911],[2,380],
[R3],[371],[539],[910],[2,382])

#study-note[Guided versus Fixed.][Across both splits, Guided gained 31 correct answers and lost 29 relative to Fixed. The net change was +0.08 percentage points (approximate 95% interval -0.53 to +0.69).]

== Evaluation sets
We used every question from the #link("https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge")[ARC-Challenge test split] and the #link("https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main")[GSM8K main test split]. No question served to select layers. We cannot exclude exposure to these public benchmarks during model pretraining.

== Scoring rule
On ARC-Challenge we labelled the choices in display order. We required the letter alone. On GSM8K we requested a single integer, allowing conventional thousands separators. Both tasks required a stop token within twelve generated tokens. These scores apply to this direct-answer format. Comparing them with benchmarks that allow reasoning traces or score option probabilities would mix protocols.

= Design and paired comparisons
The checkpoint was Qwen3-30B-A3B-Instruct-2507 with BF16 weights. Each token selected eight of 128 experts per layer. During prefill the original attention output reached the next layer before we converted the keys and values. Native kept the whole cache in BF16. Each compressed policy kept eight layers in BF16, used signed INT8 vectors with FP16 scales in the other forty, and retained every new token in BF16.

#study-table(2, 2, [Protected BF16 layers indexed from zero. Guided uses the sensitivity ranking from separate calibration passages. Each random control selects the eight lowest SHA-256 digests of a fixed seed and layer index.],
[Policy],[BF16 layers],
[Fixed],[3, 9, 15, 21, 27, 33, 39, 45],
[Guided],[1, 3, 5, 7, 16, 18, 29, 30],
[R1],[5, 12, 20, 38, 42, 43, 46, 47],
[R2],[1, 14, 17, 27, 28, 44, 46, 47],
[R3],[9, 16, 17, 19, 22, 30, 32, 33])

== Why condition the first answer?
After prefill the first logit vector comes from the original computation. Scoring that vector would bypass the cache reader. Instead, we passed both tokens of the literal `Answer:` through the cache. Reading the second token produced the logits for the first free prediction. Across the five compressed policies, 520 of 520 batches matched the native prefill logits byte for byte.

== Inference on paired questions
For question $i$, let $d_i$ be the difference in correctness indicators between two policies. A value of $+1$ means that the first policy gained a correct answer. Write $g$ for gains, $l$ for losses and $n$ for the number of questions. We report the accuracy change and the two-sided exact McNemar probability under equal odds among disagreements,
#[
#set text(size:9pt)
#show math.equation.where(block:true): set text(size:8.9pt)
$ Delta = (g-l) / n, quad p = min(1, 2 sum_(j=0)^min(g,l) binom(g+l,j) 2^(-(g+l))). $
]
The intervals use the sample variance of paired differences. In pooled estimates we use fixed weights for both splits. For split sizes $n_s$ and within-split sample variances $v_s$, the standard error is $sqrt(sum_s n_s v_s) / n$. The intervals are approximate, unadjusted and conditional on these policies. We set no equivalence margin. A nonsignificant difference therefore cannot certify equal performance.

= Routing stability
For each question we recorded the set of eight experts at all 48 layers on both conditioning tokens. Let $A_(i,j)$ and $B_(i,j)$ be the sets under Native and a compressed policy at decision $j$. The rate for that question is
$ r_i = frac(1,96) sum_(j=1)^96 bb(1) [A_(i,j) != B_(i,j)]. $
This counts one change even if several experts were replaced. It ignores order within a set. We pair the 96-decision averages by question so repeated observations within a question do not inflate the sample size.

#study-table(5, 3, [Percent of expert sets that differ from Native. Each policy contributes 112,512 decisions on ARC-Challenge and 126,624 on GSM8K. The last column is the percentage of individual expert slots retained across both splits.],
[Policy],[ARC-Challenge],[GSM8K],[Both],[Slots retained],
[Fixed],[10.11%],[13.14%],[11.72%],[98.52%],
[Guided],[9.93%],[12.80%],[11.45%],[98.55%],
[R1],[11.72%],[15.33%],[13.63%],[98.28%],
[R2],[11.83%],[15.42%],[13.73%],[98.27%],
[R3],[11.78%],[15.34%],[13.66%],[98.27%])

#figure(
  routing-plot(
  (-0.1750924345847554, -0.3883914576217953, 0.0382065884522845),
  (-1.843655195297687, -2.0606540142346925, -1.6266563763606812),
  (-0.34590598938589845, -0.6166257711446883, -0.07518620762710854),
  (-2.5650745514278497, -2.8307522062433166, -2.299396896612383),
  (-0.26553927472233374, -0.4405246843881998, -0.0905538650564677),
  (-2.225651233328873, -2.399472998792257, -2.051829467865489),
),
  caption: [Difference in changed sets, in percentage points. Values below zero favor Guided. Bars show approximate 95% paired intervals. The random reference averages three fixed choices for each question.],
)

Guided changed 27,380 of 239,136 sets. Fixed changed 28,015. Guided reduced the fraction of changes on both datasets relative to Fixed and the mean of the three random controls.

The pooled share of changed sets fell by 0.27 percentage points relative to Fixed (95% interval for the reduction, 0.09 to 0.44) and by 2.23 points relative to the random mean (2.05 to 2.40). The ARC interval against Fixed includes zero. The same comparison on GSM8K favors Guided. All three random policies matched more native token sequences than Guided despite changing more expert sets.

= Errors, formatting and speed
#study-table(6, 4, [Strict accuracy differences in percentage points. Gains and losses compare Guided with the named reference. The probability column uses the paired test in equation (1).],
[Reference],[Gains],[Losses],[Change],[95% interval],[p],
[ARC / Native],[16],[18],[-0.17],[-1.15 to +0.80],[0.864],
[ARC / Fixed],[22],[18],[+0.34],[-0.72 to +1.40],[0.636],
[GSM8K / Native],[9],[10],[-0.08],[-0.72 to +0.57],[1.000],
[GSM8K / Fixed],[9],[11],[-0.15],[-0.82 to +0.51],[0.824],
[Both / Native],[25],[28],[-0.12],[-0.69 to +0.45],[0.784],
[Both / Fixed],[31],[29],[+0.08],[-0.53 to +0.69],[0.897])

== Sensitivity to the requested format
Some answers began with the right choice or number and continued with a sentence. We therefore also read the first standalone answer, allowing trailing text and answers without a stop token. This exploratory rule was added after inspecting early outputs. It does not replace the strict score.

#study-table(6, 5, [Correct leading answers and correctly formatted responses. A well-formed answer can still be wrong. The last column counts responses that reached twelve tokens without a normal stop.],
[Cache],[ARC],[GSM8K],[Both],[Well formed],[Truncated],
[Native],[1,110],[542],[1,652],[1,703],[144],
[Fixed],[1,111],[543],[1,654],[1,694],[145],
[Guided],[1,111],[541],[1,652],[1,699],[151])

== Timing and scope
We sorted inputs by length, formed batches of up to 24 and varied policy order across the 104 batches. Each timed run used one prefill and four matched appends from the prompt suffix. We restored the cache before recording expert choices and free answers. Guided reduced the prompt cache by 41.02% and changed decoding throughput by -0.72%. With prefill included, throughput changed by -1.37% for Guided and -1.35% for Fixed.

The measurements concern one model on one RTX PRO 6000 Blackwell. Expert agreement is a diagnostic. It does not by itself establish an advantage in answer quality. The Guided run finished the four matched steps with 39.15% less cache storage. Even four BF16 appends noticeably dilute the saving on these short prompts.

#study-detail[Reproduction. The #link("https://github.com/StephaneSGL/attention-memory-benchmark/blob/v1.2.0/GUIDE-7-8.md")[reproduction guide] identifies the checkpoint and test revisions and provides the scripts for checking each table.]
#study-credit()
