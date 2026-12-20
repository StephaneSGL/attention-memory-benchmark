# How much cache can we save without losing answers?

At 32,736 prompt tokens, storing one key and value per eligible pair cut the cache nearly in half. Across four models, the number of correct answers fell from 20 to 5 out of 32. A second experiment on Qwen3-30B-A3B kept every position and reduced the precision of the stored vectors. This saved about 41% of the cache with the same scores on these questions. Both versions of the lower-precision cache took longer than native attention.

## 5. Packing every layer

Volume IV · All-layer measurements ([white](papers/04-all-layer-kv-cache.pdf) · [black](papers/04-all-layer-kv-cache-black.pdf)) · Results at 32,736 tokens ([white](assets/32k-results.png) · [black](assets/32k-results-black.png))

Each model used its [pinned checkpoint](annexes/models.json) on an RTX PRO 6000 Blackwell 96 GB. The native run used scaled dot product attention with a BF16 cache. The packed run applied R059 in every attention layer. The first four positions and the unfinished tail remained intact. Within each eligible 32-token block, the reader gave one member of each pair double weight and discarded the other after the block. The cache retained the original position indices for decoding.

| Prompt length | Native correct | Packed correct | New successes | Lost successes | Identical output sequences |
|---|---:|---:|---:|---:|---:|
| Short | 138/256 | 76/256 | 7 | 69 | 90/256 |
| 8,192 | 23/32 | 6/32 | 0 | 17 | 6/32 |
| 32,736 | 20/32 | 5/32 | 0 | 15 | 6/32 |

On 52 of the 69 short questions where packing lost a correct answer, the first generated token already differed. The intervention changed the computation during prompt processing. The short implementation used FP32 log weights during decoding. The long implementation used tiled prefill and BF16 log weights with scaled dot product attention. Comparisons across lengths therefore include an implementation change.

## 6. Keeping every position in Qwen3-30B-A3B

Volume V · Router-guided KV storage ([white](papers/05-moe-cache.pdf) · [black](papers/05-moe-cache-black.pdf)) · Layer sensitivity ([white](assets/router-sensitivity.png) · [black](assets/router-sensitivity-black.png))

The experiment kept the weights, prefill computation and expert router unchanged. Both variants stored the prefix in signed INT8 for 40 of 48 layers. Each 128-element key or value had its own FP16 scale. The remaining eight layers and every new token stayed in BF16. Layer indices start at zero.

- **Fixed** kept layers 3, 9, 15, 21, 27, 33, 39 and 45 in BF16.
- **Guided** kept layers 1, 3, 5, 7, 16, 18, 29 and 30 in BF16. Eight separate passages supplied 192 comparisons per layer before evaluation. The selection prioritized layers where an INT8 attention read most often changed the set of eight experts. Ties used the sum of total variation distances between aligned routing weights, then the layer index.

All three runs scored 38/64 on short questions, 5/8 at 8,192 tokens and 5/8 at 32,736. Each compressed run matched 78 of 80 native token sequences. The two differences in each run left the scores unchanged. The table gives percentage changes relative to that campaign's native run. A negative rate means less work completed per second.

| Prompt length | Variant | Cache saved after prefill | Cache saved after appends | Decode rate | Combined rate | Changed expert sets |
|---|---|---:|---:|---:|---:|---:|
| Short | Fixed | 41.02% | 37.49% | -2.64% | -2.72% | 3,612/18,432 |
| Short | Guided | 41.02% | 37.49% | -2.33% | -2.50% | 3,443/18,432 |
| 8,192 | Fixed | 41.02% | 40.86% | -6.13% | -5.21% | 494/2,304 |
| 8,192 | Guided | 41.02% | 40.86% | -6.08% | -5.16% | 514/2,304 |
| 32,736 | Fixed | 41.02% | 40.98% | -5.71% | -2.94% | 557/2,304 |
| 32,736 | Guided | 41.02% | 40.98% | -5.74% | -3.06% | 553/2,304 |

Guided selection changed 4,510 expert sets compared with 4,663 for fixed selection across 23,040 comparisons per variant. The short questions account for 80% of these comparisons. At 8,192 tokens, fixed selection preserved more expert sets. The scores give no evidence of an advantage for router calibration. The timing excludes the one-time calibration work.

At 32,736 tokens, the cache fell from 3.00 to 1.77 GiB. Peak PyTorch allocation fell from 64.43 to 63.20 GiB. The model weights occupied the same space throughout.

## What the tests measure

The 64 short prompts come from the validation split in [questions.csv](data/questions.csv). Each checkpoint processed eight batches of eight prompts. The eight [inventory tasks](methods/longcases.py) cover distant lookup, middle lookup, cross-record arithmetic and local controls. Each ran alone at both long lengths. The 16 long runs per checkpoint and variant reuse eight questions. All inputs were in French. Matching counts on this small set cannot establish statistical equivalence or predict quality during extended generation.

**Answer scoring.** Each restored prefix generated up to 12 tokens greedily. A correct answer had to stop normally and match the reference integer after trimming surrounding whitespace. The baseline comparisons use the native run from the same campaign, checkpoint, length and batch.

**Speed.** Each batch had one synchronized prefill, including cache conversion, and three timed continuations from the restored prefix. They replayed the last 11 short or 31 long prompt tokens with one cache append per step. The scored answers and six-step routing comparison ran separately. Campaign 5 alternated the two variants. Campaign 6 cycled through the six possible orders. One prefill per batch limits the precision of small timing differences.

**Success criterion.** A setting had to save at least 40% of cache storage after prefill and after the last append, equal the native correct count and match or exceed both native rates. None met all four requirements.

## Reading the files

Join by `campaign`, `model`, `context` and `arm`. Context takes the values `short`, `8192` and `32736`. Batch and execution rank start at zero. Empty fields mark measurements outside the scope of that experiment.

| File | Rows | Content |
|---|---:|---|
| [cache_studies.csv](data/cache_studies.csv) | 33 | One result for each checkpoint, context and variant, including native runs |
| [cache_trials.csv](data/cache_trials.csv) | 880 | One scored generation per question and setting |
| [cache_batches.csv](data/cache_batches.csv) | 264 | One batch and setting, with three wall times and three corresponding CUDA event times |
| [5-6-routing.json](annexes/5-6-routing.json) | 24 evaluation batches | Calibration results and layer-by-layer comparisons against native routing |
| [5-6-inputs.json](annexes/5-6-inputs.json) | Four checkpoints | Long input digests and on-device kernel comparisons |

- **Trials.** `correct` and `stopped` are binary. `expected` is the reference integer. `input_tokens` excludes padding. `output_tokens` includes the stop marker when present. `same_tokens` and `same_first` compare the full sequence and its first token with native. `delta` is the change in correctness. `previous_native` compares the two successive native sequences, first against campaign 4 on short prompts, then against campaign 5 on all prompts.
- **Storage.** `width` includes padding and `retained` gives the stored prefix width. `released` counts original key and value tensors released after conversion. `kv_saved_pct` covers the raw vectors. `start_pct` and `end_pct` compare sums of physical cache bytes including scales, bias or padding metadata. `cache_mib` averages the prefix storage. `live_saved_mib` compares the mean increase in allocated memory during prefill. `peak_gib` takes the largest measured PyTorch allocation during prefill and the first timed continuation.
- **Timing.** For each batch, take the median of the three wall times. Divide total appended tokens by the sum of those medians for `decode_tps`. For `total_ms`, average one prefill plus that median per batch. Throughput changes use 100 times the native time divided by the variant time, minus 100. `first_pct` uses only the first continuation and `gpu_pct` uses median CUDA event times. `decode_wins` and `faster` count batches with lower decode and combined times respectively.
- **Routing.** `same_logits` counts batches with identical final prefill logits across all three variants. Each six-step replay contributed 288 comparisons per prompt across the 48 layers. `flips` counts changes to the unordered set of selected experts. `slots_kept_pct` measures overlap among the eight choices. `top1_changed_pct` measures changes in the first choice. `mean_weight_tv` averages half the sum of absolute differences in the 128 aligned expert weights.

## Reproducing the calculations

From the repository root, run the following with Python 3.10 or later.

```bash
python3 -B verify_extra.py
python3 -B methods/test_longcases.py
```

The first command reconstructs the summaries and storage accounting from the public measurements. It checks the layer selection, paired score changes, batch orders and all reported rates. The second checks the inventory generator and expected answers. The public tables contain scores, lengths and equality flags. Rechecking the model's answer text independently requires a fresh inference run.

To check the formatted inputs, place the tokenizer files from the [pinned revisions](annexes/models.json) in four subdirectories named `q32`, `m24`, `l70` and `q30`. Use Transformers 5.24.1. The script runs offline without weights.

```bash
python3 -B methods/check_inputs.py TOKENIZER_DIRECTORY
```

The [packing code](methods/kv_all.py), [tiled attention](methods/tile.py), [mixed cache](methods/cache8.py), [INT8 packer](methods/int8pack.py) and [reader](methods/int8read.py) implement the measured variants. With PyTorch and Triton installed, the following commands compare the kernels with synthetic reference calculations in the CPU interpreter. Adding `--compile` to an individual command checks compilation for SM120. These checks do not reproduce the GPU timings.

```bash
python3 -B methods/test_tile.py
python3 -B methods/test_int8pack.py
python3 -B methods/test_int8read.py
```

Stephane LEOPOLD and AI assisted
