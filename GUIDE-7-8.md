# Independent questions and long generation

Volume VI ([white](papers/06-independent-tests.pdf) · [black](papers/06-independent-tests-black.pdf)) covers two complete test splits. Volume VII ([white](papers/07-long-context.pdf) · [black](papers/07-long-context-black.pdf)) covers eight inventory questions and a numbered sequence. The two studies ran independently on separate NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB cards. Both used [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) with unchanged BF16 weights. No fine-tuning was involved.

Routing comparison ([white](assets/routing-effect.png) · [black](assets/routing-effect-black.png)) · Cache storage ([white](assets/long-storage.png) · [black](assets/long-storage-black.png))

## How to check the results

From the repository root, run the two standard-library verifiers.

```bash
python3 -B verify_independent.py data
python3 -B verify_long.py
```

These scripts check the stored observations, timing arithmetic, storage layout and paired results. Independent answer grading requires fresh generation. The public tables omit raw model outputs and third-party questions. The original splits remain available from [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) under their respective terms.

## What changes between policies?

Every layer reads the original prompt using PyTorch scaled dot product attention. Native keeps BF16 keys and values. The other policies store the prompt cache in signed INT8 for 40 layers. Each key or value vector has 128 components and a separate FP16 scale. The eight remaining layers retain BF16, as do all appends. See [the prior calibration](GUIDE-5-6.md) for the frozen selection. Fixed protects every sixth layer starting at index 3. Guided protects 1, 3, 5, 7, 16, 18, 29 and 30. Three random policies provide additional controls in study 7.

### Study 7. Can calibration help on other questions?

The [environment record](data/independent_environment.json) gives the revisions, file checksums, hardware, software versions, layer sets and kernel checks. Marks R1, R2 and R3 in the report correspond to `rand0`, `rand1` and `rand2`. Each control uses a deterministic ranking. The seed and index are stored in the list `["frozen-protection", seed, index]`, serialized as compact JSON and ranked by SHA-256 digest. The eight lowest ranks keep BF16.

Both test splits are English. We sorted each by increasing token length and then original row order. Each group of up to 24 inputs ran under all six policies. A rotating order reversed every six batches. Two identical conditioning tokens, `Answer:`, passed through the cache before any scored prediction. This matters because the model's first prediction immediately after prefill comes from full-precision attention.

- [Trials](data/independent_trials.csv) match on split, batch and position. The primary score requires a normal stop within 12 tokens and an exact choice or integer after trimming whitespace. Letter case and correctly grouped thousands separators are ignored.
- The exploratory `leading_correct` score accepts an initial option letter without an immediately following ASCII letter or an initial integer without an attached word, fraction or decimal. It ignores subsequent commentary and does not require a stop. A truncated answer can therefore count. We added this check after inspecting early responses and kept the strict outcome as the primary measure.
- [Timed batches](data/independent_batches.csv) cover one synchronized prefill and four appends of the same prompt suffix. The model then restored the cache for routing measurements and answers. KV bytes include padding, FP16 scales and pad lengths. Peak PyTorch allocation also includes model weights and other tensors.
- [Layer observations](data/independent_layers.csv) record changes to expert membership relative to Native. Each input contributes 48 layers and two conditioning tokens. A change in the ordering of the same eight experts does not count as a set change.
- [Policy summaries](data/independent_summary.csv) use ratios of summed bytes or summed times. Positive changes in rate mean faster processing. Token agreement compares full generated sequences with Native.
- [Paired comparisons](data/independent_pairs.csv) subtract the reference from the named policy. More correct answers and fewer changes of expert sets are favorable. The random reference averages three controls per question. Its gains and losses count signs of the paired differences. Exact two-sided McNemar tests use discordant binary pairs and do not apply to the fractional reference.

Intervals use paired differences at question level, with the normal approximation and sample variance within each split. The pooled variance of the mean is the sum of split sizes times their sample variances, divided by the squared total size. All-tie intervals use the exact one-sided 95% upper bound on discordance in both directions. The tests have no multiple-comparison adjustment. Intervals do not include variation across calibration samples, model checkpoints, timing runs or random layer selections. No equivalence margin was specified.

### Study 8. What happens after a 131,072-token prompt?

The [inventory table](data/8-inventory.csv) contains eight paired French questions under three policies. Each timed interval covers prefill and 31 matched appends. The worker restored the prompt cache and separately scored a free response capped at twelve tokens. A correct answer requires a stop token and the exact integer. The scoring pass is outside the timing measurements.

The [sequence table](data/8-sequence.csv) records three trajectories at 16 checkpoints each. It takes 9,999 tokens to write the 2,000 requested lines. The test stops at 4,096 appends. `prefix_lines` counts consecutive correct lines from the start. `matching_lines` includes all correct lines in their expected positions. `valid_prefix` permits a partial last line if all its characters are correct. A stop counts in `free_tokens`. Any later forced updates count only toward storage and timing. A checkpoint is a cumulative observation on the same response.

Timing and memory fields are cumulative except for `interval_s` and `interval_peak_bytes`. Decode rate divides the appended token count by synchronized decode time. Overall rate adds the original prefill to the denominator once. Both exclude logging, grading and checkpoint inspection. The storage comparison counts every live KV tensor including scales and four bytes of metadata. The 40% threshold uses unrounded values.

## Reproducing the inputs and GPU runs

The [replay script](methods/replay/replay.py) uses a local copy of the pinned tokenizer. Without `--inference` it verifies inputs only. Study 7 downloads the pinned test files if no local copies are supplied. To use local data, pass `--data DIRECTORY` containing `arc.parquet` and `gsm.parquet`.

```bash
python3 -B methods/replay/replay.py 7 TOKENIZER_DIRECTORY
python3 -B methods/replay/replay.py 8 TOKENIZER_DIRECTORY
```

For inference, use a single RTX PRO 6000 Blackwell per process with a complete local checkpoint. The measured runtime used PyTorch 2.14.0+cu132, Transformers 5.24.1 and CUDA 13.2 in the image below. Study 7 used PyArrow 22.0.0. The driver validates the small files and shard sizes against the [model manifest](methods/replay/manifest.json). It runs GPU kernel comparisons before measuring the model.

```text
vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
```

```bash
python3 -B methods/replay/replay.py 7 CHECKPOINT_DIRECTORY --inference > independent.log
python3 -B methods/replay/replay.py 8 CHECKPOINT_DIRECTORY --inference > long.log
```

The [independent worker](methods/replay/7-worker.py) and the [long worker](methods/replay/8-worker.py) emit JSON records prefixed with `PKV`. The latter uses a [reader for extended continuations](methods/replay/8-int8read.py) and splits the feed-forward calculation into groups of 16,384 tokens under all three policies. GPU timing and numerical choices can vary across runs. Keep raw logs private if they contain generated answers.

Stephane LEOPOLD and AI assisted
