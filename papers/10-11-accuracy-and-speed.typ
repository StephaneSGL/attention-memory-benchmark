#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ How much accuracy does a smaller cache retain?],
  short: [How much accuracy does a smaller cache retain?],
  author: "Stephane LEOPOLD",
  info: [Studies 10 and 11 · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB \ Qwen3-30B-A3B-Instruct-2507 · Frozen BF16 weights],
  abstract: [Guided met the prespecified equivalence criterion for average accuracy across 34,982 questions. The difference from native BF16 was -0.046 percentage points. All four compressed caches used 41.0% less prompt KV storage than native BF16.],
)

= Correct answers by cache policy

#report-table(1, [Correct choices across the four compressed policies and the native reference.], (
  ("Evaluation", "Items", "Native", "Fixed", "Guided", "Output", "Joint",),
  ("Combined", "34,982", "29,544", "29,528", "29,528", "29,535", "29,528",),
  ("HellaSwag", "10,042", "9,035", "9,032", "9,031", "9,035", "9,030",),
  ("SWAG", "20,006", "15,985", "15,977", "15,976", "15,975", "15,975",),
  ("RACE", "4,934", "4,524", "4,519", "4,521", "4,525", "4,523",),
))

Native uses BF16 throughout. The other policies keep eight of the 48 prompt layers in BF16 and store the remaining 40 in INT8. The policies differ in which layers they protect. All appended tokens stay in BF16.


= Difference in accuracy between Guided and Native

#figure(
  interval-plot((
    ("Combined", -0.09886831473662225, -0.04573780801555086, 0.007392698705520534, "-0.099 to +0.007",),
    ("HellaSwag", -0.1265053594131855, -0.03983270264887472, 0.04683995411543606, "-0.127 to +0.047",),
    ("SWAG", -0.12241276413108432, -0.04498650404878537, 0.03243975603351359, "-0.122 to +0.032",),
    ("RACE", -0.17141895773540325, -0.06080259424402108, 0.049813769247361084, "-0.171 to +0.050",),
  ), ((-0.25, "-0.25",), (0.0, "0",), (0.25, "+0.25",)), 0.34, margin: 0.25),
  caption: [Values show Guided minus Native in percentage points. The shaded band spans ±0.25 points. Two one-sided tests at the 5% level require the entire paired 90% interval for the combined result to fall inside the band. Suite estimates describe the variation across tasks.],
)


= How many answers changed?

Guided answered 29,528 questions correctly (84.409%). Native answered 29,544 correctly (84.455%). Guided changed 152 choices, correcting 52 native mistakes and losing 68 correct answers. We scored each letter choice immediately after the fixed prefix "Answer:".

The chosen tolerance allows a net difference of one correct answer per 400 questions. It applies to this test mix. The experiments do not establish equivalence for free-form writing or long conversations.


= Does expert routing improve answer choice?

== Separating routing from output sensitivity

Fixed preserves every sixth layer. Guided uses the expert changes from a prior calibration. Output ranks layers by how much quantizing one layer shifts the answer probabilities. Joint adds the rank of the resulting expert changes. All three jobs independently selected the same layers.



#report-table(2, [Protected layers and outcomes.], (
  ("Policy", "Protected layers (zero-based)", "Accuracy", "Log loss", "Set changes",),
  ("Guided", "1, 3, 5, 7, 16, 18, 29, 30", "84.409%", "0.79407", "10.37%",),
  ("Fixed", "3, 9, 15, 21, 27, 33, 39, 45", "84.409%", "0.79461", "10.37%",),
  ("Output", "3, 5, 13, 14, 16, 17, 18, 23", "84.429%", "0.79505", "10.29%",),
  ("Joint", "0, 3, 5, 8, 14, 16, 17, 18", "84.409%", "0.79460", "9.24%",),
  ("Native", "All 48", "84.455%", "0.79768", "0.00%",),
))

Output and Joint used 32 original calibration prompts without answer keys. Lower conditional log loss in nats means more probability assigned to the key on a geometric-mean basis. Set changes count departures from the native set of eight experts over 48 layers and two tokens per item.

#pagebreak()
#figure([
  #route(accent, "Calibration   /   32 prompts without answer labels", ("Output divergence", "Rank layers by sensitivity", "Output keeps 8 layers in BF16",))
  #v(3pt)
  #route(green, "Joint calibration   /   Same prompts", ("Output and expert-set changes", "Combine both ranks equally", "Joint keeps 8 layers in BF16",))
], caption: [The two policies differ in how they rank the 48 layers. Both store the other 40 prompt layers in INT8.], placement: top, scope: "parent")

== Paired tests of superiority

#report-table(3, [Paired differences in accuracy.], (
  ("Comparison", "Gains", "Losses", "Change (pp)", "95% interval (pp)",),
  ("Guided vs. Fixed", "58", "58", "+0.000", "-0.060 to +0.060",),
  ("Joint vs. Output", "48", "55", "-0.020", "-0.076 to +0.036",),
  ("Joint vs. Fixed", "58", "58", "+0.000", "-0.063 to +0.063",),
))

Neither routing method met the criterion for superior accuracy. Joint reduced changes to expert sets by 1.05 percentage points relative to Output, yet lost seven correct answers overall. Each superiority claim required positive lower bounds for the relevant 95% intervals.

== Shared sources and tied predictions

We grouped questions connected by a source or normalized text into 12,767 clusters. The paired intervals use cluster-level residual sums. Keeping the first occurrence of each of 34,654 distinct texts gave a Guided minus Native difference of -0.046 points.

With ties broken by option order, Guided minus Fixed was +0.000 points. Splitting credit evenly across the highest-scoring choices gave +0.009 points. These sensitivity checks do not change the declared test.

= Can the new implementation match BF16 speed?

At 32K, optimized Guided ran 9.00% faster overall than original BF16. BF16 with the same projection graphs was slightly faster still. The optimized cache used 41.02% less storage after prefill and 40.98% less after 31 decode steps.

== Elapsed time at 32,736 prompt tokens

#report-table(4, [Timing at 32,736 prompt tokens.], (
  ("Method", "Prefill (ms)", "Decode (ms)", "Total (ms)", "Tokens/s", "By round",),
  ("Optimized", "2,578.33", "2,025.99", "4,604.32", "15.30", "5/8, 5/8",),
  ("Native", "2,573.99", "2,444.66", "5,018.65", "12.68", "5/8, 5/8",),
  ("Prior Guided", "2,577.13", "2,590.26", "5,167.39", "11.97", "5/8, 5/8",),
  ("Native Graph", "2,576.20", "2,014.24", "4,590.44", "15.39", "5/8, 5/8",),
))

Each value averages two rounds over eight prompts at batch size one. Correct counts refer to separate greedy answers out of eight per round. The timed path replays 31 fixed tokens three times per prefill and uses the median continuation time. Tokens/s covers decoding alone.

== Optimized throughput relative to each baseline

#report-table(5, [Throughput relative to the indicated baseline.], (
  ("Baseline", "Decode", "Combined", "95% interval (%)", "With setup",),
  ("32K / Native", "+20.66%", "+9.00%", "+8.90 to +9.10", "+6.53%",),
  ("32K / Native Graph", "-0.58%", "-0.30%", "-0.38 to -0.22", "-0.33%",),
  ("32K / Prior Guided", "+27.85%", "+12.23%", "+12.05 to +12.41", "+9.69%",),
  ("8K / Native", "+20.81%", "+16.96%", "+16.43 to +17.49", "+7.69%",),
  ("8K / Native Graph", "-0.45%", "-0.38%", "-0.97 to +0.22", "-0.46%",),
  ("8K / Prior Guided", "+27.53%", "+22.46%", "+21.90 to +23.02", "+12.76%",),
))

Throughput equals work divided by summed time. Positive values favor Optimized. Paired Fieller intervals group repetitions by prompt. The 8K test ran one round. The final column adds one graph or reader setup per arm per workload, where applicable.

== What changes in the optimized path?

Both graph variants replay the same projections, normalization and rotary operations. Optimized also binds the INT8 reader in advance and reuses its buffers. Setup took 1.71 seconds and allocated 34.7 MiB. At the measured 32K rate, the time saved over original BF16 covers setup on the fifth request.

Optimized reproduced native answers in 16 of 16 trials at 32K and 7 of 8 at 8K. Scores matched at both lengths. The speed test covers Guided, with no speed estimate for Joint or extended generation.

#finish()
