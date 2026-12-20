#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Accuracy margins and the cost of decoding],
  short: [Accuracy margins and the cost of decoding],
  author: "Stephane LEOPOLD",
  info: [Research note · Studies 6 and 9 · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB \ Qwen3-30B-A3B-Instruct-2507 · Paired reanalysis],
  abstract: [Both INT8 policies cut prompt KV storage by 41.0%. Guided kept eight layers in BF16 based on expert routing. Fixed kept eight regularly spaced layers in BF16. The following estimates use the original recorded trials.],
)

= How close was Guided to the original BF16 model?

#figure(
  interval-plot((
    ("MMLU-Pro", -0.12227933874310067, 0.0, 0.12227933874310067, "-0.122 to +0.122 pp",),
    ("MMLU", 0.008934073508921794, 0.09257940464321322, 0.17622473577750464, "+0.009 to +0.176 pp",),
    ("MMLU subset", -0.0814980324969202, 0.026903416733925208, 0.13530486596477062, "-0.081 to +0.135 pp",),
  ), ((-0.2, "-0.20",), (-0.1, "-0.10",), (0.0, "0",), (0.1, "+0.10",), (0.2, "+0.20",)), 0.24, margin: 0.2),
  caption: [The paired 90% intervals for Guided minus BF16 accuracy fall inside ±0.20 percentage points (shaded), but none fits inside ±0.10. Intervals cluster repeated question text. The MMLU subset excludes text shared with MMLU-Pro. These margins were chosen after scoring.],
)

A conservative check using one row per distinct question text supports ±0.50 points across all three sets. These tests concern multiple-choice accuracy. They cannot establish identical answers or general writing quality.

#colbreak()

= Does the router improve accuracy over fixed spacing?

On MMLU-Pro, Guided corrected 38 mistakes and lost 26 correct answers relative to Fixed. The gain of 0.100 percentage points was inconclusive (two-sided exact McNemar p = 0.169). The MMLU subset gave seven gains and seven losses.

= Where did the 32K slowdown occur?

#report-table(1, [Time and throughput at 32K.], (
  ("Stage", "BF16 (ms)", "Guided (ms)", "Extra (ms)", "Throughput change",),
  ("Combined", "4,968.71", "5,125.71", "157.00", "-3.06%",),
  ("Prompt", "2,586.14", "2,597.98", "11.84", "-0.46%",),
  ("31 decode steps", "2,382.58", "2,527.74", "145.16", "-5.74%",),
))

Decoding accounted for 92.5% of the extra time. If prompt processing stays unchanged, Guided must save 5.06 ms per decode step to match the total time of BF16. This is a target for the proposed implementation.

Study 6 used eight prompts of 32,736 tokens, one at a time. Each trial combined a timed prefill with the median of three matched continuations. These figures describe the earlier implementation.

#finish()
