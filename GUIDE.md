# Data and reproduction guide

Studies 1 through 4 use the original tables below. [Study 4](GUIDE-4.md) explains physical packing in selected layers. [Studies 5 and 6](GUIDE-5-6.md) extend packing to every layer and test a mixed-precision cache. [Studies 7 and 8](GUIDE-7-8.md) test independent questions, expert routing and extended generation.

[Studies 9 to 11](GUIDE-9-11.md) compare layer selection, answer choice and timing. [Studies 12 to 14](GUIDE-12-14.md) cover serving, long contexts and natural documents. [Study 15](GUIDE-15.md) tests reading and writing with the same model weights. The HTML files in studies/ can be opened locally without a server.

## Recompute the published results

Run from the root of the extracted archive with Python 3.11 or later.

```bash
sha256sum -c --quiet SHA256SUMS
python3 -B verify.py --math
python3 -B verify_extra.py
python3 -B verify_independent.py data
python3 -B verify_long.py
python3 -B verify_9_11.py
python3 -B verify_12_14.py
python3 -B verify_15.py
```

The mathematical checks use the archived fixtures. The remaining scripts recompute comparisons from recorded observations. Repeating the GPU experiments and checking newly generated text require the model and inputs described in the study guides.

## Reading the tables for studies 1 to 4

| File | Unit | Join keys |
|---|---|---|
| [Trials](data/trials.csv) | One scored generation | campaign, model, arm, question |
| [Scores](data/scores.csv) | One model and setting | campaign, model, arm |
| [Timings](data/timings.csv) | One batch | campaign, model, arm, start |
| [Questions](data/questions.csv) | One item with a reference integer | split, question |

Use the **pilot** split for campaigns 1 and 2, **validation** for campaigns 3 and 4. Question identifiers restart in the new split. The models saw the text in `original_input_fr` after chat formatting. The English translations are for readers. Evaluating them would constitute a new experiment.

Each set has four equal categories. Arithmetic asks for a calculation, code for the output of a Python snippet, logic for an integer deduction, and lookup for a locker code. Text must match the expected integer after surrounding whitespace is removed. Decoding was greedy with a 12-token cap. A normal stop and finite output were required.

- `input_tokens` excludes padding. `output_tokens` counts generated IDs, including the end marker when present.
- `correct`, `stopped` and `same_tokens` are binary. The last compares the full generated ID sequence with the native run.
- `delta` is the change in correctness relative to native for that same question and model. The only possible values are -1, 0 and 1.
- `den_nonpositive` and `nonfinite` are counts from the intervention hooks. They cover instrumented calls only. Native zeros carry no diagnostic information. Campaign 4 leaves the denominator field blank because the experiment did not count it.
- `layers` gives zero-based model indices. `same` counts identical token sequences. `cuts` counts missing normal stops. `won` and `lost` count changes in correctness. The four category columns count correct answers.
- `start` is the zero-based offset within a split. `batch` is the number of items. `seconds` measures wall time for a batch or the sum across batches in the score table. Campaign 4 sums prefill, preparation and free decoding for these 160 batch timings. Use the separate replay table for controlled comparisons. Fixed order, first-pass initialization and variable stopping times confound direct speed comparisons.

## Models and variants

The [model manifest](annexes/models.json) identifies the checkpoints and immutable revisions. Q4 denotes Qwen4-35B-A3B-FP8, Q32 Qwen3-32B, M24 Mistral Small 24B Instruct 2501, L70 Red Hat's dynamic FP8 Llama 3.3 70B Instruct, and Q30 Qwen3-30B-A3B Instruct 2507. The public dataset contains no weights or adapters.

1. **Qwen4 pilot** used vLLM and tested the first, first five, last or all ten softmax layers. The linear layers stayed active. `mix10` interpolates 90% native and 10% affine outputs. The dense control recomputes softmax in FP32.
2. **Layer sweep** used Transformers with SDPA. `onlyN` applies R040 to layer N. `raw5` and `rawAll` use the affine rule over the first five or all layers. `guard5` and `guardAll` impose a positive lower bound. Native and dense runs are the controls. The 16 prompts ran in batches of 14 and 2.
3. **Held-out comparison** ran batches of eight on the selected layer or the window ending at that index. The layer maximizing pilot R040 accuracy was chosen before these 64 questions were evaluated. Ties went to the lowest index. `dense` is a full FP32 read on the target layer. `alternate` alternates which member of a pair gets double weight. `R058` and `R059` use the sign rules in Volume I. `den59` changes the denominator alone. `R040` and `mix10` use the earlier affine intervention. `dense5`, `alt5`, `R058x5` and `R059x5` affect five layers.

4. **Physical packing** used the same 64 inputs, layer indices and model revisions as campaign 3. Native SDPA runs alongside the full and packed R059 readers. `full1` and `packed1` use the selected layer. `full5` and `packed5` use that layer and its four predecessors. Only completed 32-token blocks after the first four positions are eligible. A block must end before the last prompt token to take effect. Newly decoded tokens stay intact. The full and packed readers share a log bias of ln(2) for the retained representative. The full reader masks the other member with negative infinity. The packed reader replaces the K and V tensors with smaller allocations and releases the old references. Both use the same FP32 attention arithmetic for decoding.

## Reading the physical cache results

Volume III ([white](papers/03-physical-kv-cache.pdf) · [black](papers/03-physical-kv-cache-black.pdf)) reports eight model-by-depth comparisons. [The environment record](annexes/4-environment.json) lists the device, library versions, head counts, prompt lengths and tokenizer input digests. All three tables below refer only to campaign 4.

| Table | What one row represents | Key | Rows |
|---|---|---|---:|
| [cache_comparison](data/cache_comparison.csv) | One comparison of packed, full and native attention | model, layers | 8 |
| [cache_pairs](data/cache_pairs.csv) | Paired outputs for a validation question | model, layers, question | 512 |
| [cache_replays](data/cache_replays.csv) | One timed batch | model, arm, repeat, start | 960 |

### Matching the workload

For quality, models generate freely. For timing, each setting receives the identical native continuation from the corresponding batch. The first token belongs to prefill. The remaining steps count every slot in the batch of eight, including slots for rows that already stopped. The run order rotates by batch and round and reverses every other round. Each of six rounds contains eight batches per setting. The figures describe repeated work on a single allocation per model.

In `cache_replays`, `order` is the zero-based condition order within a round and batch. `layers` is the count of modified layers. `width` includes the original left padding. `stored_width` gives the padded length used by those layers after packing. `decode_slots` excludes prefill. `prefill_ms`, `packing_ms` and `decode_ms` are synchronized wall times. `cuda_ms` is the CUDA event interval around decoding. The combined workload sums the three wall times. It excludes scoring and logging.

### Comparing bytes

Each eligible block removes 16 positions per KV head. For a row with n input tokens, the retained length is n - 16 × floor((n - 5) / 32). A rectangular batch uses the maximum retained length among its eight rows. For example, 68 input tokens leave 52 positions, while 69 leave 37. The longest input can therefore require fewer positions than a shorter one.

- All memory columns in `cache_replays` are bytes. `post_kv` and `last_kv` count underlying key and value tensor storage across the model after prompt processing and after decoding. The matching `selected` columns count only modified layers. The `meta` columns count the extra multiplicity bias. `released_tensors` counts old K and V tensor references verified to have expired.
- The four snapshots are `start` before prefill, `before` at the end of prefill before packing, `after` immediately after cache preparation, and `finish` at the end of decoding. `allocated` is live PyTorch memory, `reserved` includes reusable allocator blocks, and `peak` is the phase high-water mark. The experiment excludes memory outside the PyTorch allocator.
- In `cache_comparison`, `fraction_pct` is the percentage saved on selected KV tensors. `whole_cache_pct` uses all KV tensors. Both use summed bytes over the batches. `saved_payload_mib` is average KV storage saved per batch. `metadata_mib` is the packed reader's extra bias. Live savings subtract the initial allocation from each run before comparing. The reported minimum and maximum live savings use native as the reference. `final_live_vs_native_mib` measures savings at the last decode step.
- `peak_increase_mib` is the absolute packed peak minus the absolute native peak. Positive means the packed run used more memory at peak. `peak_vs_full_mib` measures the reduction in peak allocation above baseline relative to the full R059 reader. It is zero in all eight comparisons. One MiB is 1,048,576 bytes.

### Comparing speed and answers

A positive paired percentage means faster throughput. For each round, divide the sum of reference times across batches by the corresponding sum of packed times, subtract one and multiply by 100. Report the median of those six ratios. The median of paired changes can differ from a ratio of median rates.

- `median_pct_vs_full`, `min_pct`, `max_pct` and `faster_rounds` compare decode times with the matched full reader. `cuda_pct` is the corresponding median from CUDA events. `median_pct_vs_native` compares decoding with native SDPA. `combined_pct_vs_native` and `combined_pct_vs_full` include all three phases. `extra_packing_ms` and `decode_saved_ms` are average differences per batch against full R059.
- In `cache_pairs`, `identical` covers the complete packed and full token sequences. `gain` is packed correctness minus full correctness. `same_first_token` compares the prefill token. `same_prior` and `full_same_prior` compare each condition with the corresponding R059 output in campaign 3. These fields are binary except for `gain`, which can be -1, 0 or 1.
- The same question can have a different answer even when its score stays the same. In the five-layer comparison only two Mistral sequences differed between full and packed. The packed answer became correct on `arithmetic-16`. Both versions missed `arithmetic-15`.

The studies used short prompts and greedy decoding with limited output lengths. They do not measure performance on large context windows, simultaneous production traffic or fused GPU kernels.

## Supporting measurements

In `annexes/`, each numbered prefix gives the campaign and model. Files ending in `-measurements.json` contain device information and measurement events. The other JSON files give summaries. The CPU measurements on Phi 3.5 Mini are separate in [phi35.json](annexes/phi35.json). They compare captured activations, with no decoding.

In campaign 3, each diagnostic triple records relative denominator error, relative attention-output error and the number of eligible blocks for the last input query. Pair choices are packed by row, most significant bit first, with zero padding at the end of each row. Five-layer sign comparisons use the first modified layer, where incoming states still match. Logical sparsity measures how many positions have weight zero. The full cache remained allocated.

## Offline verification

Run from the root of a downloaded copy using Python 3.11 or newer. The first two commands use only the standard library and GNU Coreutils. The third executes the ten included mathematical reference scripts on the CPU.

```bash
sha256sum -c SHA256SUMS --quiet
python3 -B verify.py
python3 -B verify.py --math
```

The first verifier reconstructs the original 331 scores and the question-level sign-flip distributions from 8,560 graded observations. It also reconstructs all eight memory and speed comparisons from the 960 timed batches and 512 pairs. It matches each mathematical output to the digest recorded on the server. With `--math` it also reproduces those outputs byte for byte. The reference archive preserves the original identifiers, comments and serialized keys verbatim for this check.

The [intervention code](methods/) includes the affine rule, pair selector, synthetic control and tensor checks. With PyTorch available, run `python3 -B methods/test_pairs.py` for the algebra and masking tests. For physical packing, run `python3 -B methods/test_kv.py` with PyTorch and Transformers. The tensor tests use synthetic inputs with the original batch shapes. No model is downloaded. The recorded model runs are not repeated. The published observations omit generated free text and output token IDs. They support reaggregation and paired analysis. Independent regrading requires a new inference run.

## Attribution

Use [CITATION.cff](CITATION.cff) or [BibTeX](CITATION.bib). The [license](LICENSE) distinguishes the papers and dataset from the research software.

Stephane LEOPOLD and AI assisted
