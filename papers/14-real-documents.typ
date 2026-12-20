#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ A smaller cache on public documents],
  short: [A smaller cache on public documents],
  author: "Stephane LEOPOLD",
  info: [Study 14 · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB · Qwen3-30B-A3B-Instruct-2507],
  abstract: [Fixed met the prespecified ±5-point accuracy margin on this mix of public documents. Each document counted equally. BF16 scored 59.92% and Fixed scored 60.29%, an observed gain of 0.37 percentage points.#v(7pt) #align(center,text(size:8.7pt)[*40.36%* less KV memory per token · *294 documents* 2,266 paired questions · *64,691 tokens* longest complete input])],
)

= Accuracy difference in percentage points, Fixed minus BF16

#figure(
  interval-plot((
    ("Primary", -3.14, 0.37, 4.1,),
    ("Overlap check", -3.21, 0.38, 4.2,),
  ), ((-5.0, "-5",), (0.0, "0",), (5.0, "+5",)), 6, margin: 5),
  caption: [The dot marks the observed difference. The line shows a conservative 90% confidence interval. The shaded band spans the prespecified ±5-point margin. The overlap check groups documents that share substantial passages.],
)

#report-table(1, [Two ways to group passages.], (
  ("Analysis", "Units", "Difference", "Interval, points", "TOST p",),
  ("Distinct documents", "294", "+0.37", "[-3.14, +4.10]", "0.0056",),
  ("Grouped passages", "287", "+0.38", "[-3.21, +4.20]", "0.0075",),
))

== Which questions changed?

Both versions answered 1,837 questions correctly and both missed 393. Fixed recovered 19 answers that BF16 missed and lost 17 that BF16 answered correctly. Across all questions, BF16 scored 1,854 out of 2,266 and Fixed scored 1,856. These counts give every question the same weight.

== What the memory figure means

The 48-layer model kept its original BF16 weights. Fixed preserved the KV cache in BF16 in eight evenly spaced layers and used INT8 with scales in the other 40. Measured storage fell from 98,304 to 58,624 bytes per token. Both servers reserved 16 GiB for the cache. The ratio applies to individual cache entries. It says nothing about total model size, total GPU allocation or response time.

= Why the weighting matters

QuALITY asks many questions about each article. LongBench v2 usually asks one question about a long context. Giving each document one vote prevents the articles with the most questions from dominating the main comparison.

#report-table(2, [Accuracy averaged across documents.], (
  ("Corpus", "Texts", "Questions", "BF16", "Fixed", "Change, points",),
  ("QuALITY", "115", "2,086", "84.92%", "85.00%", "+0.08",),
  ("LongBench v2", "179", "180", "43.85%", "44.41%", "+0.56",),
  ("Combined", "294", "2,266", "59.92%", "60.29%", "+0.37",),
))

#report-table(3, [Accuracy averaged across questions.], (
  ("Corpus", "BF16 right", "Fixed right", "BF16", "Fixed", "Change, points",),
  ("QuALITY", "1,775", "1,776", "85.09%", "85.14%", "+0.05",),
  ("LongBench v2", "79", "80", "43.89%", "44.44%", "+0.56",),
  ("Combined", "1,854", "1,856", "81.82%", "81.91%", "+0.09",),
))

QuALITY supplies 92.1% of the questions and 39.1% of the distinct documents. The LongBench v2 subset supplies 7.9% of the questions and 60.9% of the documents. The two tables summarize the same answers under different weighting rules.

== Question counts by input length

#report-table(4, [Matched outcomes within each length band.], (
  ("Input tokens", "Questions", "BF16 right", "Fixed right", "Gains", "Losses", "Change, points",),
  ("Under 8K", "1,951", "1,657", "1,657", "12", "12", "0.00",),
  ("8K to <16K", "162", "129", "129", "2", "2", "0.00",),
  ("16K to <32K", "89", "37", "40", "4", "1", "+3.37",),
  ("32K and above", "64", "31", "30", "1", "2", "-1.56",),
))

At 32K and above, BF16 answered 31 of 64 questions correctly and Fixed answered 30. One K denotes 1,024 tokens. Each band covers different material. The rows describe this sample and cannot establish how increasing the context length changes accuracy on a particular document.

= Where the answers differed

The counts below refer to complete four-choice responses. A gain means only Fixed was right. A loss means only BF16 was right. The domain sizes vary widely, so even one disagreement can move a small subgroup by many points.

#report-table(5, [Correct answers and changes by task.], (
  ("Task", "Questions", "BF16 right", "Fixed right", "Gains", "Losses",),
  ("Reading comprehension", "2,086", "1,775", "1,776", "13", "12",),
  ("Single document", "77", "39", "42", "4", "1",),
  ("Multiple documents", "63", "25", "24", "2", "3",),
  ("Code repositories", "5", "1", "1", "0", "0",),
  ("Dialogue history", "20", "7", "6", "0", "1",),
  ("In-context learning", "13", "7", "7", "0", "0",),
  ("Structured data", "2", "0", "0", "0", "0",),
))

== Answer format and shared mistakes

#report-table(6, [Response format by policy.], (
  ("Policy", "Correct", "Wrong letter", "Other invalid", "Cut off",),
  ("BF16", "1,854", "412", "0", "0",),
  ("Fixed", "1,856", "410", "0", "0",),
))

The grader required a single uppercase letter, A through D, after trimming exterior whitespace. Every completion had to stop naturally within 16 generated tokens. Model replies differed as text on 44 questions. Only 36 changed correctness. The rest of the text changes left both policies with the same grade.

== Document-level differences

Fixed improved the average score on 18 documents and reduced it on 17. On the other 259 documents, both policies achieved the same score. A tied document can contain both gains and losses. The companion tables contain each paired grade and the input length, along with a separate list of all changes in correctness.

#colbreak()

= How the comparison was tested

== Selection and execution

We used the complete QuALITY validation split from SCROLLS. Of the 503 LongBench v2 records, 309 exceeded the initial limit of 262,144 characters, 12 more exceeded 65,536 tokens after formatting and two repeated shorter contexts. We kept each included text intact. Each server processed the same 17,935,865 input tokens in 310 batches with greedy decoding and prefix caching disabled. We checked the returned prompt identifiers against the input tokens and reconstructed every answer from the generated token IDs.

== Decision rule

For each document, we subtracted its BF16 fraction correct from its Fixed fraction correct. We averaged these differences across 294 documents. The primary comparison requires an observed BF16 average of at least 50% and two one-sided tests at the 5% level. Confidence limits come from a finite-sample test for independent, bounded document differences. The appendix in the archive gives the derivation. The smaller margins below are descriptive.

#report-table(7, [Decision by equivalence margin.], (
  ("Margin", "Two one-sided tests, p", "Statistical criterion",),
  ("±5 points", "0.0056", "Pass",),
  ("±3 points", "0.7228", "Inconclusive",),
  ("±2 points", "1.0000", "Inconclusive",),
  ("±1 point", "1.0000", "Inconclusive",),
  ("±0.25 points", "1.0000", "Inconclusive",),
))

== Limits on generalization

Even perfect agreement would require 373 independent documents for a one-point margin with this method. The overlap check reduces 294 documents to 287 groups. Further shared material, pretraining exposure to public tests and a single server per policy limit inference. The test covers English multiple-choice answers on this checkpoint. It does not evaluate free-form generation, 128K inputs, response speed or other models.

#block(text(size:8.5pt,fill:muted)[Qwen/Qwen3-30B-A3B-Instruct-2507 \ 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe])

#block(text(size:8.6pt,link("https://huggingface.co/datasets/tau/scrolls/tree/927b875150ac8f02262ddd3b078d33a9debc935b")[QuALITY / Pang et al. · Validation split from SCROLLS]))

#block(text(size:8.6pt,link("https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9")[LongBench v2 / Bai et al. · Selected public contexts]))

#finish()
