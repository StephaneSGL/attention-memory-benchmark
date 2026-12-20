#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Reading and writing with a smaller cache],
  short: [Reading and writing with a smaller cache],
  author: "Stephane LEOPOLD",
  info: [Study 15 · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB · Qwen3-30B-A3B-Instruct-2507],
  abstract: [On Qwen3-30B-A3B-Instruct-2507, a mixed INT8 cache used 40.36% fewer bytes per token. On short articles, it met the ±1-point equivalence criterion. On assembled inputs above 32K, it met the ±5-point equivalence criterion. The writing test exposed unsupported claims under both policies.#v(7pt) #align(center,text(size:8.7pt)[*5,091* paired requests · *96* written responses])],
)

= Accuracy by reading task

#report-table(1, [Article and file accuracy. Changes and margins are in percentage points.], (
  ("Task", "BF16", "Fixed", "Change", "95% interval", "Margin", "Conclusion",),
  ("Short articles", "92.50%", "92.34%", "-0.16", "[-0.57, +0.23]", "±1", "Established",),
  ("Assembled >32K", "85.16%", "85.16%", "0.00", "[-3.005, +3.005]", "±5", "Established",),
))

Each article or assembled context receives one vote. Changes and intervals are in percentage points, Fixed minus BF16. The intervals are marginal. Both primary comparisons use a one-sided threshold of 0.025 in each direction and require at least 60% BF16 accuracy.

== How much memory changed?

Both servers retained all model weights in BF16. Fixed kept eight of the 48 KV layers in BF16 and stored the remaining 40 in INT8 with scales per token and head. The measured footprint fell from 98,304 to 58,624 bytes per stored token. Both servers allocated about 16 GiB to KV.

At this fixed reservation, the usable cache grew from 174,720 to 292,992 token slots shared across requests. This is a capacity measurement. The experiment does not estimate a reduction of total GPU memory, model size or inference time.

== Scope

The reading experiments use multiple-choice answers. The 48 writing tasks have short prompts. The primary design cannot establish one-point equivalence for arbitrary documents or extended writing.

#figure([
  #route(accent, "Reading   /   Matched prompts for BF16 and Fixed", ("4,883 short questions", "640 questions reused", "160 files × 4 answers",))
  #v(3pt)
  #route(red, "Writing   /   Two policies per prompt", ("24 short tasks + 24 reports", "96 written responses", "Paired checks and blind review",))
], caption: [The two reading tests share questions. The writing test uses separate prompts. The exploratory long-answer supplement is scored separately.], placement: top, scope: "parent")

= One question alone or four in a file

RACE validation supplied 4,887 multiple-choice questions. Four had repeated options after normalization. The remaining 4,883 span 1,389 distinct passages. Each answer was generated from the same prompt under both policies. Both servers reached the output limit on the same short question. Each received zero credit.

== From answers to scores

#report-table(2, [Matched questions and complete files.], (
  ("Request", "BF16", "Fixed", "Gains", "Losses", "Change",),
  ("All questions alone", "4,522/4,883", "4,515/4,883", "10", "17", "-0.14",),
  ("Matched questions alone", "584/640", "582/640", "0", "2", "-0.31",),
  ("Matched questions in files", "545/640", "545/640", "7", "7", "0.00",),
  ("All four correct in a file", "86/160", "86/160", "2", "2", "0.00",),
))

This table weights questions equally except for the last row, which scores complete files. A gain means only Fixed was correct. Files place four target articles among unrelated passages and shuffle the questions. Topic mix is matched, but length, question count and format change together.

== Where the evidence appears

#report-table(3, [Results by target position.], (
  ("Location in file", "BF16", "Fixed", "Gains", "Losses", "Change",),
  ("Article 1 by depth", "134/160", "135/160", "2", "1", "+0.62",),
  ("Article 2 by depth", "134/160", "134/160", "1", "1", "0.00",),
  ("Article 3 by depth", "133/160", "134/160", "3", "2", "+0.62",),
  ("Article 4 by depth", "144/160", "142/160", "1", "3", "-1.25",),
))

Each of 160 assembled inputs contains 33,260 to 41,667 tokens. The target articles start near 8%, 34%, 60% and 86% of the file. The four answers contribute a single average per file. The 640 questions are reused from the short evaluation and excluded from any combined estimate.

== Natural documents remain a separate question

On the 64 previously evaluated natural inputs strictly above 32,768 tokens in Study 14, BF16 answered 31 correctly and Fixed answered 30. The retrospective 90% interval was \[-10.52, +6.52\] points. That evidence remains inconclusive. The constructed files here do not increase that sample.

= Completion, compliance and factual support

Each policy wrote 24 short explanations or messages and 24 reports in four sections. We preserved both drafts, including errors. Short requests allowed 512 output tokens and reports allowed 1,536. All 96 responses reached a natural stop.

== What the models generated

#report-table(4, [Length, compliance and blinded review.], (
  ("Genre and policy", "Token range", "Median", "≥1,000", "Cutoffs", "Strict pass", "Flags",),
  ("Short prose / BF16", "111–177", "145", "0", "0", "3/24", "7/24",),
  ("Short prose / Fixed", "111–173", "142.5", "0", "0", "3/24", "11/24",),
  ("Reports / BF16", "803–1,171", "938.5", "6", "0", "1/24", "12/24",),
  ("Reports / Fixed", "779–1,092", "948", "7", "0", "1/24", "13/24",),
))

Counts include the end token. A strict pass requires layout, minimum length, limited copying, factual anchors and the absence of forbidden details. Flags count answers where both blinded AI readers identified a consequential unsupported claim or factual reversal.

== Why a failed check needs inspection

#report-table(5, [What triggered the writing checks.], (
  ("Genre and policy", "Anchors", "Anywhere", "Overlap", "Layout", "Figures", "Disagree",),
  ("Short prose / BF16", "95/96", "95/96", "0", "24", "12", "1",),
  ("Short prose / Fixed", "95/96", "95/96", "0", "24", "14", "1",),
  ("Reports / BF16", "184/192", "191/192", "17", "23", "14", "2",),
  ("Reports / Fixed", "168/192", "191/192", "13", "21", "17", "2",),
))

Anchors are literal facts in the required location. Anywhere is a supplementary scan that ignores section boundaries. Overlap counts replies sharing 12 consecutive words with the prompt. Layout counts passes. Figures counts replies with an extra number. Disagree counts split flags.

Report 07 gave “35 confirmed comments” in both versions. The checker required “35 comments” and could not parse expanded headings. Both replies also repeated the superseded figure, contrary to the request.

In short reply 20, Fixed supplied hours of 9:00 to 5:00 and a supervision rule absent from the source. Literal coverage alone cannot establish factual accuracy. Each cohort is too small to infer an effect on writing quality.

= A paired test for bounded differences

== Units and decisions

Let d be the difference in accuracy for a passage or a file, with Fixed first. Each d lies between −1 and 1. Let m denote the equivalence margin as a fraction. The test uses one factor per unit, even if a unit contains multiple questions. Let n be the number of units.

#set math.equation(numbering: "(1)")
$ p = min (1, max_(s in { -1, +1 }) (1 - 0.8 m)^n / (product_(i=1)^n (1 + s ⋅ 0.8 d_i))) . $

Before capping at one, the reciprocal ratio for the applicable direction has expectation at most one under its boundary null. Independence gives a product of means. The arithmetic-geometric mean inequality bounds that product, and Markov’s inequality controls the rejection probability. Reject both directional nulls at 0.025. Bonferroni controls error across the two primary claims at 5%.

#report-table(6, [Sensitivity to grouping and overlap.], (
  ("Check", "Units", "Change", "95% interval", "p at ±1",),
  ("Short articles", "1,389", "-0.16", "[-0.57, +0.23]", "0.0002",),
  ("Near matches grouped", "1,382", "-0.17", "[-0.58, +0.23]", "0.0002",),
  ("Prior overlaps removed", "1,372", "-0.13", "[-0.53, +0.27]", "0.0001",),
  ("Assembled files", "160", "0.00", "[-3.005, +3.005]", "0.3392",),
))

At ±5 points the file test gives p = 0.0018. At ±1 point, even zero paired differences require at least 460 independent units by this rule. The intervals assume independent units within each comparison. Shared topics or source conventions may reduce effective information. Neither corpus is a random sample of all user requests.

== Reproduction and limitations

RACE validation provided the keys. Additional article text from its training split served only as reading material. The model revision begins 0d7cf23991f4. The vLLM image begins 5db74326d369. Four AI reviewers read one panel each. Their judgments may share biases. Each configuration ran once, with greedy decoding and prefix caching disabled.

#block(text(size:8.6pt,link("https://huggingface.co/datasets/ehovy/race/tree/2fec9fd81f1dc971569a9b729c43f2f0e6436637/all")[Source data ehovy/race • 2fec9fd81f1d / Protocol, hashes and raw evidence in the archive]))

= Long answers after long documents

The twelve shortest single- and multi-document QA cases above 32,768 tokens in Study 14 supplied this separate test. We retained each file, question, four choices and answer key. Instead of asking for a single letter, we requested an explanation with two short excerpts and a final choice. New prompts range from 33,587 to 39,528 tokens.

== How many answers met each requirement?

#report-table(7, [Exploratory supplement, 12 long requests.], (
  ("Outcome per request", "BF16", "Fixed",),
  ("Final line parsed at a natural stop", "12/12", "12/12",),
  ("Correct final choice", "7/12", "7/12",),
  ("At least 512 generated tokens", "12/12", "12/12",),
  ("At least 1,000 generated tokens", "0/12", "0/12",),
  ("Two distinct, matching excerpts", "2/12", "1/12",),
  ("Correct choice, excerpts, layout and ≥512 tokens", "1/12", "1/12",),
  ("Cut off at 1,280 tokens", "0/12", "0/12",),
))

#colbreak()

The combined measure requires a correct final choice, at least 512 generated tokens and two valid excerpts in the requested positions. The 1,000-token row is descriptive. Matching excerpts must be distinct and contain four to ten whitespace-delimited units. Matching preserves case and punctuation.

== What the source check can verify

BF16 produced 558 to 692 tokens per reply. Fixed produced 516 to 730. Of 24 excerpt slots per configuration, 11 for BF16 and 8 for Fixed matched a passage after whitespace normalization. A match locates the words in the document. It cannot certify their relevance or the interpretation.

Both policies answered the same seven questions correctly. Ignoring case and punctuation raised excerpt matches to 14 for BF16 and 11 for Fixed in a separate check. One answer changes the score by 8.33 points. The documents were reused, so this supplement cannot establish equivalence.

#block(text(size:8.6pt,link("https://huggingface.co/datasets/zai-org/LongBench-v2")[Source data zai-org/LongBench-v2 • 2b48e494f2c7 / Supplementary protocol and raw logs in the archive]))

#finish()
