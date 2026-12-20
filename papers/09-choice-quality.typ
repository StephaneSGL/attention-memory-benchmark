#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Does router calibration improve answer choice?],
  short: [Does router calibration improve answer choice?],
  author: "Stephane LEOPOLD",
  info: [Study 9 · Paired comparison · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB · Qwen3-30B-A3B],
  abstract: [MMLU-Pro showed no clear accuracy advantage for Guided. Selecting layers by expert routing (Guided) instead of regular spacing (Fixed) gained 38 correct answers and lost 26. Both cut prompt KV storage by 41.0% relative to native BF16.],
)

= Correct choices under three cache policies

#report-table(1, [Choices by test.], (
  ("Test", "Items", "Native", "Fixed", "Guided", "Change", "Exact p",),
  ("MMLU-Pro", "12,032", "6,664", "6,652", "6,664", "+0.100 pp", "0.169",),
  ("MMLU", "14,042", "11,173", "11,181", "11,186", "+0.036 pp", "0.522",),
  ("MMLU subset", "7,434", "6,309", "6,311", "6,311", "+0.000 pp", "1.000",),
))

Change is Guided minus Fixed in percentage points. The MMLU subset omits questions whose normalized text also occurs in MMLU-Pro. The suites overlap and must be read separately.


= Difference in accuracy with paired 95% intervals

#figure(
  interval-plot((
    ("MMLU-Pro", -0.030579033784886855, 0.09973404255319149, 0.23004711889126983, "-0.031 to +0.230",),
    ("MMLU", -0.05156062516450102, 0.03560746332431278, 0.12277555181312658, "-0.052 to +0.123",),
    ("MMLU subset", -0.09865499567601718, 0.0, 0.09865499567601718, "-0.099 to +0.099",),
  ), ((-0.3, "-0.30",), (-0.15, "-0.15",), (0.0, "0",), (0.15, "+0.15",), (0.3, "+0.30",)), 0.33, margin: none),
  caption: [Positive values favor Guided. Intervals group repeated question text within each test. The exact two-sided McNemar test in Table 1 counts discordant rows. A result near zero cannot establish equivalence.],
)

#colbreak()

= Why score the answer directly?

The earlier ARC test sometimes penalized a correct choice followed by an explanation. This study asks which available option the model prefers. It feeds the two tokens of "Answer:" through the cache, then ranks only the valid letter continuations. All policies see the same question and the same option order.

On MMLU-Pro, Native answered 55.39% correctly. Fixed scored 55.29% and Guided scored 55.39%. Guided changed 139 native choices. It corrected 40 native mistakes and lost 40 previously correct answers, leaving the total unchanged.

These results concern direct multiple choice. The test does not measure free-form reasoning or writing.

#pagebreak()
#figure([
  #route(accent, "Fixed   /   Regular spacing", ("48 prompt layers", "Protect every sixth layer", "8 BF16 + 40 INT8 layers"))
  #v(3pt)
  #route(green, "Guided   /   Router calibration", ("48 prompt layers", "Select by expert routing", "8 BF16 + 40 INT8 layers"))
], caption: [Each policy uses the same precision budget. The set of protected layers changes.], placement: top, scope: "parent")

= Expert routing and answer confidence

== How often did the set of experts change?

Native uses BF16 throughout. Fixed keeps every sixth prompt layer in BF16. Guided uses eight layers selected by router calibration. Both compress the other 40 prompt layers to INT8. We compared the eight experts chosen at each of 48 layers on both answer-prefix tokens with those chosen by Native.

#report-table(2, [Expert-set changes relative to Native.], (
  ("Test", "Fixed", "Guided", "Change", "95% interval (pp)",),
  ("MMLU-Pro", "10.40%", "10.25%", "-0.147 pp", "-0.218 to -0.076",),
  ("MMLU", "11.38%", "11.24%", "-0.139 pp", "-0.208 to -0.070",),
  ("MMLU subset", "11.53%", "11.35%", "-0.177 pp", "-0.273 to -0.082",),
))

On MMLU-Pro, the policies chose different letters 117 times. One was correct on 64 of those questions. The policy with fewer changes to the expert set won 34 and lost 22. The policies had the same number of changes on 8. This comparison is exploratory.


#colbreak()

== Probability assigned to the correct choice

#report-table(3, [Mean log loss in nats.], (
  ("Test", "Native", "Fixed", "Guided", "Change", "95% interval (nats)",),
  ("MMLU-Pro", "2.83795", "2.82756", "2.83014", "+0.00258", "+0.00047 to +0.00469",),
  ("MMLU", "1.15792", "1.15562", "1.15481", "-0.00082", "-0.00214 to +0.00050",),
  ("MMLU subset", "0.85827", "0.85683", "0.85700", "+0.00017", "-0.00154 to +0.00188",),
))

Lower mean log loss is better. We normalize probabilities over the offered choices. On MMLU-Pro, Guided tracked native routing more closely but had slightly higher log loss than Fixed. Both tables show Guided minus Fixed with paired intervals clustered by question text.

== Sensitivity and scope

Keeping the first occurrence of each of the 11,641 distinct MMLU-Pro question texts gives an accuracy change of +0.103 points. Splitting credit evenly across tied top choices on the full test gives +0.065 points.

On MMLU, splitting credit changes the estimate from +0.036 to -0.018 points. The primary analysis breaks ties by display order.

The two suites share 6,512 normalized question texts. We report them separately. All 682 batches had matching prefill logit hashes across the three policies. This evaluation covers one frozen checkpoint, one run per suite and prompts up to 1,674 tokens. It does not measure throughput or long-form generation.

#block(text(size:8.5pt,fill:muted)[Qwen3-30B-A3B-Instruct-2507 \ Revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe])

#finish()
