#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Does closer routing improve answers?],
  short: [Does closer routing improve answers?],
  author: "Stephane LEOPOLD",
  info: [Study 10 reanalysis · Qwen3 MoE · Paired calibration analysis · 19 December 2026],
  abstract: [Adding an expert-routing criterion reduced discrepancies with the original model by 10.2%. On the same 34,982 questions, the calibrated policy gained 48 correct answers and lost 55.],
)

= A controlled change to layer selection

Both policies use the same 32 unlabeled calibration prompts. Output ranks layers by the change in answer probabilities after individual compression. Joint gives that ranking and the ranking of expert-set changes equal weight. This moves the BF16 protection on layers 13 and 23 to layers 0 and 8. Both policies still compress 40 of 48 prompt layers to INT8.

For each question, compare the eight selected experts against BF16 at 48 layers on two fixed answer-prefix tokens. Count each differing set once, regardless of expert order. The unit of analysis is a paired question. The 96 comparisons within a question are dependent.

#report-table(1, [Expert-set changes on the recorded Study 10 outputs.], (
  ("Dataset", "Questions", "Output changes", "Joint changes", "Reduction",),
  ("HellaSwag", "10,042", "96,133", "85,459", "11.10%",),
  ("SWAG", "20,006", "195,481", "180,737", "7.54%",),
  ("RACE", "4,934", "54,067", "44,223", "18.21%",),
  ("Combined", "34,982", "345,681", "310,419", "10.20%",),
))

#colbreak()

Across 3,358,272 expert-set comparisons, the disagreement rate fell from 10.293% to 9.243%. The paired difference was -1.050 percentage points, with an approximate 95% interval of -1.099 to -1.001. Retaining one question per normalized text gave a 10.21% relative reduction.

= The answer score did not improve

Output answered 29,535 questions correctly and Joint answered 29,528. The change was -0.020 percentage points, with a 95% interval of -0.076 to +0.036. Even on questions where Joint moved closer to BF16 routing, the score changed in both directions. It gained 28 answers and lost 26.

Intervals use paired differences clustered by linked source and repeated text, with 12,767 clusters. This retrospective comparison covers short direct-choice inputs on the frozen Qwen3 checkpoint. It does not measure long-context generation, latency or a causal link from a particular expert to a correct answer.

#block(text(size:8.5pt,fill:muted)[Qwen3-30B-A3B-Instruct-2507 / RTX PRO 6000 Blackwell 96 GB / BF16 weights])

#finish()
