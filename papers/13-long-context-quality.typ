#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Long-context accuracy with a smaller cache],
  short: [Long-context accuracy with a smaller cache],
  author: "Stephane LEOPOLD",
  info: [Study 13 · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB · Qwen3-30B-A3B-Instruct-2507],
  abstract: [Guided met the ±5-point accuracy margin at 32K. At 8K, the data could not rule out a larger loss. Across 384 synthetic documents, Guided answered 296 questions correctly and the original BF16 cache answered 303 correctly.#v(7pt) #align(center,text(size:8.7pt)[*40.36%* less KV memory per token · *48 layers* 40 INT8 and 8 BF16 · *16 GiB* cache budget per server])],
)

= Correct answers on matched questions

#report-table(1, [Exact answers by prompt length.], (
  ("KV policy", "8,192 tokens", "32,768 tokens", "Both lengths",),
  ("BF16", "153 / 192 (79.7%)", "150 / 192 (78.1%)", "303 / 384",),
  ("Guided", "148 / 192 (77.1%)", "148 / 192 (77.1%)", "296 / 384",),
  ("Fixed", "151 / 192 (78.6%)", "151 / 192 (78.6%)", "302 / 384",),
  ("Output", "149 / 192 (77.6%)", "149 / 192 (77.6%)", "298 / 384",),
  ("Joint", "150 / 192 (78.1%)", "152 / 192 (79.2%)", "302 / 384",),
))

#figure(
  interval-plot((
    ("8K", -6.99, -2.6, 0.04,),
    ("32K", -3.98, -1.04, 1.18,),
  ), ((-5.0, "-5",), (0.0, "0",), (5.0, "+5",)), 8, margin: 5),
  caption: [Accuracy difference in percentage points, Guided minus BF16. The dot marks the observed difference. Each line is a separate confidence interval with at least 90% coverage. Both must fit strictly inside the shaded range of ±5 points. The combined score cannot replace either test.],
)

#report-table(2, [Guided against BF16 at each length.], (
  ("Input", "Gains", "Losses", "Change", "Interval, points", "TOST p",),
  ("8K", "0", "5", "-2.60", "[-6.99, +0.04]", "1.0000",),
  ("32K", "0", "2", "-1.04", "[-3.98, +1.18]", "0.0099",),
))

== How close is close enough?

We required both lengths to pass. Guided missed this target at every margin tested, from 0.25 to 5 points. With 192 pairs per length, even perfect agreement cannot establish a one-point margin under this test. All four mixed policies used 58,624 bytes per token including scale factors, down from 98,304 with BF16. The model weights stayed in BF16.

= Where the answers changed

Each cell counts complete, correct answers out of 32. The two lengths use different documents. The five cache policies received the same questions in the same order, in batches of four. Sixteen pilot questions per policy are excluded.

#report-table(3, [8,192 input tokens.], (
  ("Task", "BF16", "Guided", "Fixed", "Output", "Joint",),
  ("Single code", "32", "32", "32", "32", "32",),
  ("Corrected code", "31", "31", "31", "31", "31",),
  ("Ordered codes", "31", "31", "31", "31", "31",),
  ("Four-line handover", "32", "31", "32", "32", "31",),
  ("Linked records", "11", "9", "9", "9", "9",),
  ("Shipment comparison", "16", "14", "16", "14", "16",),
))

#report-table(4, [32,768 input tokens.], (
  ("Task", "BF16", "Guided", "Fixed", "Output", "Joint",),
  ("Single code", "32", "32", "32", "32", "32",),
  ("Corrected code", "32", "32", "32", "32", "32",),
  ("Ordered codes", "31", "31", "31", "32", "32",),
  ("Four-line handover", "31", "30", "31", "30", "30",),
  ("Linked records", "10", "10", "11", "10", "11",),
  ("Shipment comparison", "14", "13", "14", "13", "15",),
))

== Common failures and changes in correctness

All five policies answered 296 questions correctly and all five missed 77. The remaining 11 questions separate at least two policies. Of the shared misses, 42 required linking two records and 32 required comparing quantities. Guided missed 7 questions BF16 got right and corrected none of its errors. The two returned identical text on 355 questions.

== Scoring and completion

Answers had to end naturally and match the reference after whitespace normalization. Ordered codes allow spaces around commas. The grader preserves case, punctuation and order. The limits were 64 new tokens for short answers and 240 for handovers. Every cutoff counts as an error. Cutoffs by policy were BF16 1, Guided 1, Fixed 1, Output 1, Joint 1. Two grading implementations agreed on all 2,000 responses, including the pilots.

= Does expert routing help?

The experiment did not establish an accuracy advantage from adding the routing signal. Output and Joint used the same 32 separate calibration prompts. Joint adds the rank of expert-set changes to the rank of output divergence, replacing two of the eight protected layers.

== Paired comparisons over 384 questions

#report-table(5, [Changes in correctness by policy pair.], (
  ("First vs second", "Gains", "Losses", "Ties", "Change, points", "One-sided p",),
  ("Joint vs Output", "5", "1", "378", "+1.04", "0.1094",),
  ("Joint vs Fixed", "3", "3", "378", "0.00", "0.6562",),
  ("Guided vs Fixed", "0", "6", "378", "-1.56", "1.0000",),
))

The primary test did not pass, so these results are descriptive. A gain means only the first policy in a pair was correct. Exact one-sided McNemar tests exclude ties. Joint gained five answers and lost one against Output. Against Fixed, the three gains and three losses canceled out.

== Joint minus BF16 at the stricter secondary threshold

#report-table(6, [Joint against BF16.], (
  ("Input", "Gains", "Losses", "Change", "95% interval, points", "TOST p",),
  ("8K", "1", "4", "-1.56", "[-6.06, +1.90]", "0.1370",),
  ("32K", "3", "1", "+1.04", "[-2.28, +5.06]", "0.0274",),
))

The primary test requires at least 116 correct BF16 answers at each length and two one-sided equivalence tests per length at 5%. If it passes, Joint must meet the ±5-point margin at both lengths at 2.5% per tail and beat both controls at p \< 0.025 each. The separate Guided vs Fixed claim also requires p \< 0.025. Each interval describes one length.

= Scope and reproducibility

Each policy ran on one separate NVIDIA RTX PRO 6000 Blackwell 96 GB server with vLLM and Triton attention. Readback verified the cache format in every layer. The servers used fixed 16 GiB cache pools. A smaller per-token footprint does not imply the same reduction in total GPU memory. The intervals assume independent documents within this synthetic task mix. Shared templates and single-server variation limit extrapolation to other workloads, 128K inputs and other models.

#block(text(size:8.5pt,fill:muted)[Qwen/Qwen3-30B-A3B-Instruct-2507 \ 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe])

The companion archive contains the frozen protocol, calibration, response logs, independent checks and per-question evidence. No timing hypothesis was tested.

= What the scores hide

Fixed and Joint each scored 302. Fixed changed the outcome of three BF16 answers and Joint changed nine. The table counts gains and losses against BF16. Identical replies include shared errors. The study did not designate Fixed for a formal equivalence test.

#report-table(7, [Changes against BF16 and exact text matches.], (
  ("Policy", "8K gains", "8K losses", "32K gains", "32K losses", "Identical replies",),
  ("Guided", "0", "5", "0", "2", "355 / 384",),
  ("Fixed", "0", "2", "1", "0", "357 / 384",),
  ("Output", "0", "4", "1", "2", "354 / 384",),
  ("Joint", "1", "4", "3", "1", "354 / 384",),
))

== How the incorrect replies differ

#report-table(8, [One failure category per incorrect reply.], (
  ("Observed pattern", "BF16", "Guided", "Fixed", "Output", "Joint",),
  ("Token limit reached", "1", "1", "1", "1", "1",),
  ("Full answer with extra text", "4", "4", "4", "3", "4",),
  ("Code from a different record", "43", "46", "41", "46", "39",),
  ("Code absent from the records", "27", "28", "29", "28", "29",),
  ("Only one requested code", "0", "0", "0", "0", "0",),
  ("Other incorrect reply", "6", "9", "7", "8", "9",),
))

Each failed answer enters one row, in the order shown. An answer with extra text may contain conflicting codes. Of the 77 questions all five policies missed, 59 received identical replies. These categories describe the text. They do not identify the cause of an error or change the original score.

== Two 32K examples from the paired answers

#block(text(size:8.5pt,fill:muted)[Blue School / civic-test-32768-extract-21])

The reference places the delivery in the "covered entrance hall". BF16 and Fixed reproduced the handover correctly. Guided placed it in the "former ticket office". The error changes the location even after whitespace normalization.

#block(text(size:8.5pt,fill:muted)[Glen Chapel and Willow Mill / civic-test-32768-compare-29])

Glen Chapel shipped 14 boxes and Willow Mill shipped 71. The question asked for the code belonging to the smaller shipment. Joint alone returned IRON-PANDA. The other four policies all returned LIGHT-DUCK. Neither example by itself establishes that one policy is better.

#finish()
