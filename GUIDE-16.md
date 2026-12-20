# Study 16 | Mixed and uniform KV caches at a fixed memory budget

Stephane LEOPOLD · 20 December 2026 · One Key per Pair

[White PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget.pdf) · [Black PDF](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/papers/16-equal-budget-black.pdf) · [Manuscript](https://github.com/StephaneSGL/attention-memory-benchmark/blob/main/papers/16-equal-budget.typ) · [Numerical results](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/studies/16-results.json) · [Evidence ZIP](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/studies/16-evidence.zip) · [Verifier](https://github.com/StephaneSGL/attention-memory-benchmark/blob/main/verify_16.py)

## What changes when a fifth request arrives?

Each request occupies 129 blocks of 32 tokens after generation starts. Four need 516 blocks. Five need 645. With the same 512 MiB cache budget per device, the mixed policy holds 572 blocks per GPU. Both uniform caches hold 661. The two GPU ranks contain different head partitions of the same logical positions.

| Policy | KV bytes/token across both ranks | Allocated bytes/GPU | Positions | Sustained decodes at five clients | Output tokens/s at five | First text p95 | Exact matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 58,624 | 536,526,848 | 18,304 | 4 | 1.772 | 41.43 s | 35/60 |
| INT8 | 50,688 | 536,076,288 | 21,152 | 5 | 1.852 | 34.92 s | 34/60 |
| FP8 | 50,688 | 536,076,288 | 21,152 | 5 | 1.890 | 34.31 s | 36/60 |

[Capacity and throughput on white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/assets/study-16.png) · [On black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/assets/study-16-black.png)

[Response order on white](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/assets/study-16-latency.png) · [On black](https://raw.githubusercontent.com/StephaneSGL/attention-memory-benchmark/main/assets/study-16-latency-black.png)

Each uniform cache sustained five simultaneous decodes in all six repetitions. With the mixture the last response in the batch started later, even though the fourth started earlier. All requests eventually completed. FP8 gained 6.67% over the mixture and 2.05% over INT8 at five clients. The host moved expert weights over PCIe throughout. Run order, hardware and transfers limit the interpretation of timing differences.

## Recalculate the tables and plots offline

Download the verifier, the two study files and the plot input. Preserve the relative paths below. No accelerator, model, network or third-party Python module is needed for the checks. Use Python 3.10 or later.

```text
verify_16.py
studies/16-results.json
studies/16-evidence.zip
papers/16-plot.json
```

```sh
python3 -I -B verify_16.py
```

The verifier recomputes the three cache geometries, 54 offloaded partition digest matches per policy, peak VRAM readings, main request totals, scheduler work, first-text and completion quantiles, aggregate rates, paired scores, and auxiliary coverage. It checks the two charts against the source values. The evidence ZIP contains numeric JSON files and digests. It has no executables, request text, generated answers, host identifiers or private paths. It supports independent analysis of the measured runs. Full inference also requires the local worker extension, original checkpoint and runtime.

The three primary folders are `mixed`, `int8` and `fp8`. Their group files contain client seconds, request counters, scheduler steps and transfer counters for rank zero. Within a group, row order follows the transmitted workload plan. Step times are relative to group start. The memory files use elapsed seconds, bytes for host counters and MiB for NVIDIA readings. Host sample times and VRAM sample times use different sampler origins. The 50 ms guard recorded minima over all checks and wrote an approximately one-second series. The two control folders contain five-layer checksums. The independent partition checks are in `weights.json`.

## Protocol and scope

- The model is [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) at revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. The 16 BF16 files total 61,066,575,656 bytes. The model has 48 layers, 128 experts per layer and eight active experts per token.
- The local vLLM build used commit `f9fbce215ef9621ac041f4add064233867c9a845`, PyTorch 2.14.0+cu132, NVIDIA driver 595.112.07, eager execution, Triton attention and MoE, tensor parallelism two, disabled prefix caching, 32-token blocks, 16,416 tokens per sequence, at most five sequences and 2,048 scheduled tokens per step. NCCL peer-to-peer transfers were disabled. The KV budget was 536,870,912 bytes per GPU. See the [engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/).
- The two NVIDIA RTX PRO 2000 Blackwell cards execute the model. A local worker extension stages selected BF16 expert matrices from the Radeon RX 7900 XT (16 layers) and host RAM (11 layers). The remaining 21 layers of expert weights stay on the compute devices. Each rank has a 576 MiB GPU buffer. This arrangement differs from a server with all weights on the compute GPUs.
- The fixed mixture uses `int8_per_token_head` with zero-based layers 3, 9, 15, 21, 27, 33, 39 and 45 left in BF16. The uniform alternatives use `int8_per_token_head` or `fp8_per_token_head` throughout. This is a new fixed-policy comparison. It does not evaluate router calibration or a full BF16 cache.
- The engine seed was 20261220, the request seed was 723094, and temperature was zero. The shared plan SHA-256 is `4e8b8674716def0770f8bdfbfb995eb6944d90b82b6d04995c068bd9467c5917`. Six warm-up requests per policy are excluded. The subsequent order of simultaneous client counts was (1,4,5), (4,5,1), (5,1,4), (5,4,1), (4,1,5), (1,5,4). Each timed request had 4,096 input tokens and 16 forced output tokens. Aggregate throughput is total generated tokens divided by total elapsed batch time.
- For each cache, 60 additional synthetic requests ran sequentially. The counts by length were 12, 18, 18 and 12 at 1,024, 4,096, 8,192 and 16,384 tokens. Half followed one association and half followed two. A trimmed exact match to six digits was required, with at most 12 output tokens. The code positions were approximately 7%, 49% and 93% by record index. Link position changed as well. A split by position is exploratory.
- Each direct task scored 30/30. The two-link scores were 5/30, 4/30 and 6/30, in the order mixed, INT8 and FP8. No paired comparison had more than two discordances. These data do not establish a quality winner or demonstrate equivalence.
- A sustained peak is the maximum number of requests decoding together over two or more consecutive pure decode steps. A first-text time ends at the first nonempty streamed fragment. The p95 is the observation at rank ceil(0.95 times sample size). For the response-order figure, sort first-text times inside each five-client batch, then take the median at each rank across the six batches.
- Each comparison in `pairs` expresses the first policy relative to the second. Changing the reference changes the percentage. The verifier enumerates all 46,656 paired bootstrap samples of six trial indices with replacement. The intervals capture within-run dispersion. Each policy was loaded once, in the order mixed, INT8, FP8.
- Across the three primary runs the smallest sampled host availability was 18.70 GiB. There were no out-of-memory kills or swap allocations in the test groups. The sampled peaks were 15,432 and 15,429 MiB on the two compute GPUs. A polling interval can miss transients. See [Linux memory accounting](https://docs.kernel.org/filesystems/proc.html).

## Separate interrupted control

The `aux-fp8` folder contains 30 timing requests and 48 scored retrieval cases, excluded from every primary table. The auxiliary cache used 557,162,496 bytes per GPU, a common multiple of the two block geometries. The run imposed a six-digit output mask on retrieval and added CUDA events on rank zero. All 48 saved retrieval decisions agree with the corresponding main FP8 decisions. The 16,384-token group was incomplete. The driver reported [NVIDIA Xid 175 and 154](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html). No temperature or board power was logged during the incident. No thermal diagnosis, format-specific failure or ranking at this second budget follows from it.

## Rebuild both editions

Follow the [shared style guide](https://github.com/StephaneSGL/attention-memory-benchmark/blob/main/papers/PAPER-STYLE.md). The code below regenerates the figure values, standalone PNGs and paired PDFs in a working copy. To build Study 16 alone, place its manuscript, figure source, plot data, figure builder and the shared style and build files together in an isolated `papers` directory.

```sh
python3 -I -B verify_16.py --write-plot
python3 papers/build_16_figures.py
python3 papers/build_editions.py --check
```

The paper and both figures share one source per figure and one set of measured values. The white and black editions have identical text and pagination. Please credit Stephane LEOPOLD, *One Key per Pair, Study 16*, 20 December 2026. Paper and figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](https://github.com/StephaneSGL/attention-memory-benchmark/blob/main/LICENSE) for software attribution. AI assisted the implementation and editing.
