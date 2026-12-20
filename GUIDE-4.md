# What happened when we packed five layers?

**Can a language model keep just one entry from each pair in its memory and still get the answer right?**

We tried it on four models. For each eligible pair, we kept one entry and doubled its weight. We did this in five layers, removed the unused entries from GPU memory and asked each model the same 64 questions.

The models got **138 out of 256 answers right**, exactly the same total as the original models. Three answers improved and three got worse. The shorter cache saved memory after the models read the prompts. The full run took longer on every model.

Read Volume III ([white](papers/03-physical-kv-cache.pdf) · [black](papers/03-physical-kv-cache-black.pdf)) · [Compare the measurements](data/cache_comparison.csv) · [Explore studies 1 through 4](data/scores.csv) · [Verify the results](GUIDE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/physical-cache-black.png">
  <img src="assets/physical-cache.png" alt="Five-layer packing saved 2.68% to 4.83% of the whole cache. Combined throughput fell 1.99% to 4.07% versus native attention.">
</picture>

[Figure on white](assets/physical-cache.png) · [Figure on black](assets/physical-cache-black.png)

## Where did the memory go?

Take Llama 70B. The five layers we changed used **42.83% less space** for keys and values. The model has 80 layers, so that saved **2.68% of its entire key-value cache**. Across batches of eight prompts, PyTorch reported 9.51 MiB less live memory on average once the prompt had been read.

Peak memory tells a different story. The prototype builds the full cache first, then packs it. By then the run has already reached its peak. On Qwen3-32B, peak allocation was 223.61 MiB higher than on the original model. The same peak occurred when we ran the selection rule without removing entries.

| Five modified layers | KV space saved in those layers | Peak increase vs. native | Decoding rate vs. native | Overall throughput vs. native |
|---|---:|---:|---:|---:|
| Qwen3-32B | 38.95% | 223.61 MiB | -0.15% | -2.15% |
| Mistral Small 24B | 38.60% | 0.27 MiB | -0.30% | -3.13% |
| Llama 3.3 70B FP8 | 42.83% | 0.26 MiB | -1.43% | -1.99% |
| Qwen3-30B-A3B | 39.00% | 0.14 MiB | -1.10% | -4.07% |

These are short prompts of 59 to 224 tokens, with up to 12 generated tokens. We replayed the same continuation six times per setting and compared paired times. Overall throughput includes prompt processing, cache preparation and decoding. The [all-layer experiment](GUIDE-5-6.md) extends the test to longer prompts with a different layer selection.

## Which answers changed?

We used two controls. **Native** is the model's usual attention. **Full** uses the R059 selection rule but leaves the discarded entries in memory with zero weight. **Packed** runs the same rule and physically removes them.

| Correct out of 64 | Native | Full, 1 layer | Packed, 1 layer | Full, 5 layers | Packed, 5 layers |
|---|---:|---:|---:|---:|---:|
| Qwen3-32B | 37 | 36 | 36 | 37 | 37 |
| Mistral Small 24B | 26 | 26 | 26 | 25 | 26 |
| Llama 3.3 70B FP8 | 37 | 36 | 36 | 37 | 37 |
| Qwen3-30B-A3B | 38 | 38 | 38 | 38 | 38 |
| **Total out of 256** | **138** | **136** | **136** | **137** | **138** |

With five modified layers, packing preserved 254 of 256 token sequences compared with Full. Both changes were on Mistral arithmetic questions. One was about how long a 90 Wh battery can power a 12 W load. Packing turned that answer from incorrect to correct. The other answer stayed wrong.

Compared with Native, 222 of 256 sequences stayed identical. All 64 locker-code lookups succeeded in both settings. The small test set and repeated questions limit what we can conclude about accuracy elsewhere.

### Why did the earlier five-layer result change?

Campaign 3 scored **135/256** with R059. It multiplied probabilities after softmax. Campaign 4 adds a log weight before softmax, which is equivalent in exact arithmetic. Floating-point rounding can change the next token. The full-cache score with that implementation was **137/256**. Comparing **137 with 138** isolates the storage change in this experiment.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/paired-results-black.png">
  <img src="assets/paired-results.png" alt="Campaign 3 only. Correct answers gained and lost against native attention under three selection rules.">
</picture>

[Figure on white](assets/paired-results.png) · [Figure on black](assets/paired-results-black.png)

[Return to the complete benchmark](README.md)

Stephane LEOPOLD and AI assisted
