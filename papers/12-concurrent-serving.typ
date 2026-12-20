#import "style.typ": *
#import "results.typ": *

#show: paper.with(
  title: [One Key per Pair \ Eight long requests on one GPU],
  short: [Eight long requests on one GPU],
  author: "Stephane LEOPOLD",
  info: [Study 12 · 19 December 2026 · RTX PRO 6000 Blackwell 96 GB · Qwen3-30B-A3B-Instruct-2507],
  abstract: [With the same 16 GiB cache allowance, mixed precision let eight 32K requests decode together. The BF16 server reached five. The extra room came with a longer wait for the first token.],
)

= A fixed budget for two cache formats

Two private servers ran the same frozen Qwen3 checkpoint on separate cards. Both used BF16 model weights, 48 attention layers and Triton attention. Only the cache policy differed. We disabled prefix sharing and used independent prompts. No training was involved.

#report-table(1, [Cache allocation and peak concurrency.], (
  ("Cache", "Bytes per token", "32-token blocks", "Slots", "Peak at 32K",),
  ("BF16", "98,304", "5,461", "174,720", "5",),
  ("Mixed INT8", "58,624", "9,157", "292,992", "8",),
))

Each BF16 layer stores a key and a value for four heads of 128 components. Each compressed head stores 128 signed bytes and one four-byte scale for each of the key and value vectors. Eight layers retain BF16 and the remaining 40 use INT8, including for newly generated tokens.

#block(breakable:false)[
  #set text(size:9pt)
  *BF16* \ $48 times 2 times 4 times 128 times 2 = 98304$ bytes per token. \
  *Mixed* \ $8 times 2048 + 40 times 2 times 4 times (128 + 4) = 58624$ bytes per token.
]

The live tensors confirm a 40.36% reduction per token. Excluding one null block per pool leaves 67.69% more usable token positions. The two allocations are 17,178,820,608 and 17,178,238,976 bytes respectively. Both remain close to 16 GiB.

= Concurrent decoding under load

In each pass, eight clients submitted separate 32,768-token prompts and requested 128 new tokens. A stream counts only when the scheduler assigns it a single token after processing its entire prompt. Clients in the queue do not count.

#report-table(2, [Two passes with eight clients.], (
  ("Cache", "Peak streams", "Steps with eight", "Preemptions", "Seconds¹",),
  ("BF16", "5/5", "0/0", "0/0", "39.44 / 39.65",),
  ("Mixed INT8", "8/8", "70 / 70", "0/0", "48.13 / 48.16",),
))

¹ Each pair gives the first and reverse-order pass. Time runs from the first HTTP submission through the last completed stream, including queueing and prompt processing. Both passes met the eight-stream criterion with the mixed cache.

#figure([
  #route(accent, "BF16   /   16 GiB cache budget", ("48 layers in BF16", "98,304 bytes per token", "5 simultaneous 32K streams",))
  #v(3pt)
  #route(green, "Mixed INT8   /   16 GiB cache budget", ("8 BF16 + 40 INT8 layers", "58,624 bytes per token", "8 simultaneous 32K streams",))
], caption: [Eight clients submit requests to each server. Each stream counts only during active decoding.], placement: top, scope: "parent")

= More capacity, longer response times

Mixed INT8 delivered fewer output tokens per second in all seven workloads. At eight simultaneous 32K requests, output throughput fell by 17.9%.

== Matched throughput

Every timed request produces exactly 128 tokens, even if an end token appears. Each cell gives two passes in execution order. The change compares total output divided by total elapsed time across both passes.

#report-table(3, [Output throughput including prompt processing.], (
  ("Prompt", "Requests", "BF16 tokens/s", "Mixed tokens/s", "Pooled change",),
  ("8,192", "1", "98.37 / 97.81", "92.61 / 92.68", "-5.6%",),
  ("8,192", "8", "176.74 / 175.82", "161.89 / 162.15", "-8.1%",),
  ("8,192", "12", "192.17 / 191.86", "174.80 / 174.82", "-9.0%",),
  ("32,768", "1", "23.84 / 23.70", "19.21 / 19.21", "-19.2%",),
  ("32,768", "5", "26.17 / 25.98", "20.82 / 20.82", "-20.2%",),
  ("32,768", "8", "25.96 / 25.83", "21.28 / 21.26", "-17.9%",),
  ("32,768", "9", "26.04 / 26.01", "21.15 / 21.16", "-18.7%",),
))

== When the extra time appears

With one 32K request, the mixed server took 1.32 seconds longer to return its first token on average. The next 127 token intervals took 1.06 seconds in total, versus 1.10 for BF16. The first-token measurement includes transport, scheduling and prompt processing.

#report-table(4, [Time to first token and subsequent decoding.], (
  ("One request", "First token", "Next 127", "Mean gap", "Total¹",),
  ("8K / BF16", "0.432 s", "0.873 s", "6.87 ms", "1.305 s",),
  ("8K / Mixed INT8", "0.514 s", "0.868 s", "6.83 ms", "1.382 s",),
  ("32K / BF16", "4.288 s", "1.096 s", "8.63 ms", "5.385 s",),
  ("32K / Mixed INT8", "5.607 s", "1.057 s", "8.32 ms", "6.664 s",),
))

¹ Means of two passes. Total time includes stream closure. The mean gap runs from first to last token and excludes the initial wait.

These are two repetitions per load on separate GPUs. They describe the measured service and cannot isolate one kernel or establish a fleet-wide speed difference. The next useful experiment is to profile prompt processing separately from subsequent decoding.

#colbreak()

= The quality question remains open

BF16 completed none of the 20 tasks exactly. Mixed INT8 completed one. With so few successes, these prompts cannot establish equivalent accuracy or an advantage from expert routing.

== Answers with natural stopping

Each retrieval answer requires four ordered values from a synthetic manifest. The model must look up a value, resolve a revision, follow a link or compare two entries. Extended tasks require 48 transformed records in order and a final END line. Any extra material or length cutoff fails the whole request.

#report-table(5, [Answer quality and stopping behavior.], (
  ("Test", "Cache", "Exact", "In position¹", "Cutoffs", "Wall time",),
  ("8K retrieval", "BF16", "0/8", "8 / 32", "1", "4.57 s",),
  ("8K retrieval", "Mixed", "1/8", "8 / 32", "1", "5.22 s",),
  ("32K retrieval", "BF16", "0/8", "8 / 32", "1", "35.75 s",),
  ("32K retrieval", "Mixed", "0/8", "10 / 32", "0", "45.75 s",),
  ("8K extended", "BF16", "0/4", "14 / 192", "1", "13.70 s",),
  ("8K extended", "Mixed", "0/4", "3 / 192", "1", "13.35 s",),
))

¹ The positional score counts individual values or records at the correct index. An early omission can shift every later record. The retrieval limit was 96 new tokens. Extended answers needed 721 tokens before the end token and had a 1,024-token limit.

The mixed cache recovered one complete 8K lookup that BF16 missed. On extended tasks, it reproduced 3 of 192 records at the expected index, compared with 14 for BF16. Neither server completed an extended task correctly. Time per correct extended answer is therefore undefined.

= Scope and reproducibility

The mixed policy retains BF16 at layers 1, 3, 5, 7, 16, 18, 29 and 30, numbered from zero. The server uses FP32 scales and compresses appended tokens. Study 11 used FP16 scales for the prompt and appended BF16 tokens. This test has no evenly spaced INT8 control.

Each server ran two warmups, five scored batches of four requests and 14 load batches. The archive includes the frozen inputs, scheduler traces and two independent audit programs. A more informative quality test needs a wider range of difficulty with tasks the baseline can reliably complete.

#block(text(size:8.5pt,fill:muted)[vLLM f247de72b / Qwen revision 0d7cf2399 / PyTorch 2.14.0 / CUDA 13.2])

#finish()
