#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Does routing stability improve answer quality?],
  short: [Does routing stability improve answer quality?],
  author: "Stephane LEOPOLD",
  info: [Research note · Study 7 · Paired reanalysis · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB · Qwen3-30B-A3B],
  abstract: [Guided protects the eight layers most sensitive to changes in expert selection. Fixed protects eight evenly spaced layers. Both compress the other forty prompt layers. The small lead for Guided disappears when we score the first answer separately from the required format.],
)

= Where the two-answer lead came from

#report-table(1, [Scoring rules for 2,491 questions.], (
  ("Scoring rule", "Fixed", "Guided", "Gains", "Losses", "Change", "Exact p",),
  ("ARC, strict", "368", "372", "22", "18", "+0.34 pp", "0.636",),
  ("GSM8K, strict", "543", "541", "9", "11", "-0.15 pp", "0.824",),
  ("Both, strict", "911", "913", "31", "29", "+0.08 pp", "0.897",),
  ("Both, first answer", "1,654", "1,652", "10", "12", "-0.08 pp", "0.832",),
))

Gains and losses compare Guided with Fixed on each question. Changes are in percentage points. The exact two-sided McNemar test conditions on the number of disagreements.

All 40 strict disagreements on ARC began with the correct letter in both runs. In 33 cases, one answer included extra material. In seven, one response reached the token cap. This gave Guided four extra points on ARC. It lost two on GSM8K, where the numbers themselves differed.

#colbreak()

= How large could the accuracy difference be?

#figure(
  interval-plot((
    ("Strict answer", -0.5293433958670295, 0.08028904054596547, 0.6899214769589606,),
    ("First answer", -0.44945558869387786, -0.08028904054596547, 0.2888775076019469,),
  ), ((-0.6, "-0.6",), (-0.3, "-0.3",), (0.0, "0",), (0.3, "+0.3",), (0.6, "+0.6",)), 0.75, margin: none),
  caption: [Guided minus Fixed, in percentage points. Both approximate 95% paired intervals include zero. The first-answer rule was exploratory. Neither result establishes equivalence.],
)

= Does the more stable policy win on the same question?

The first-answer scores disagreed on 22 questions. The two policies tied in routing changes on two. On the other 20, the policy that changed fewer expert sets won ten times and lost ten times. The exact 95% interval for its conditional win probability runs from 27.2% to 72.8%.

A second exploratory comparison chose the most stable of five compressed policies for each question. It improved the first-answer score by 0.17 percentage points over Fixed (95% interval from -0.11 to +0.44). This comparison requires the native reference and all five runs. It cannot provide a practical gain by itself.

#block(text(size:8.6pt,link("https://github.com/StephaneSGL/attention-memory-benchmark/blob/v1.2.0/GUIDE-7-8.md")[Source data and protocol · RTX PRO 6000 Blackwell / Benchmark v1.2.0]))

#finish()
