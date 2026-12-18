# Data and reproduction guide

## Reading the tables

| File | Unit | Join keys |
|---|---|---|
| [Trials](data/trials.csv) | One scored generation | campaign, model, arm, question |
| [Scores](data/scores.csv) | One model and setting | campaign, model, arm |
| [Timings](data/timings.csv) | One batch | campaign, model, arm, start |
| [Questions](data/questions.csv) | One item with a reference integer | split, question |

Use the **pilot** split for campaigns 1 and 2, **validation** for campaign 3. Question identifiers restart in the new split. The models saw the text in `original_input_fr` after chat formatting. The English translations are for readers. Evaluating them would constitute a new experiment.

Each set has four equal categories. Arithmetic asks for a calculation, code for the output of a Python snippet, logic for an integer deduction, and lookup for a locker code. Text must match the expected integer after surrounding whitespace is removed. Decoding was greedy with a 12-token cap. A normal stop and finite output were required.

- `input_tokens` excludes padding. `output_tokens` counts generated IDs, including the end marker when present.
- `correct`, `stopped` and `same_tokens` are binary. The last compares the full generated ID sequence with the native run.
- `delta` is the change in correctness relative to native for that same question and model. The only possible values are -1, 0 and 1.
- `den_nonpositive` and `nonfinite` are counts from the intervention hooks. They cover instrumented calls only. Native zeros carry no diagnostic information.
- `layers` gives zero-based model indices. `same` counts identical token sequences. `cuts` counts missing normal stops. `won` and `lost` count changes in correctness. The four category columns count correct answers.
- `start` is the zero-based offset within a split. `batch` is the number of items. `seconds` measures wall time for a batch or the sum across batches in the score table. Fixed order, first-pass initialization and variable stopping times confound direct speed comparisons.

## Models and variants

The [model manifest](annexes/models.json) identifies the checkpoints and immutable revisions. Q4 denotes Qwen4-35B-A3B-FP8, Q32 Qwen3-32B, M24 Mistral Small 24B Instruct 2501, L70 Red Hat's dynamic FP8 Llama 3.3 70B Instruct, and Q30 Qwen3-30B-A3B Instruct 2507. The public dataset contains no weights or adapters.

1. **Qwen4 pilot** used vLLM and tested the first, first five, last or all ten softmax layers. The linear layers stayed active. `mix10` interpolates 90% native and 10% affine outputs. The dense control recomputes softmax in FP32.
2. **Layer sweep** used Transformers with SDPA. `onlyN` applies R040 to layer N. `raw5` and `rawAll` use the affine rule over the first five or all layers. `guard5` and `guardAll` impose a positive lower bound. Native and dense runs are the controls. The 16 prompts ran in batches of 14 and 2.
3. **Held-out comparison** ran batches of eight on the selected layer or the window ending at that index. The layer maximizing pilot R040 accuracy was chosen before these 64 questions were evaluated. Ties went to the lowest index. `dense` is a full FP32 read on the target layer. `alternate` alternates which member of a pair gets double weight. `R058` and `R059` use the sign rules in Volume I. `den59` changes the denominator alone. `R040` and `mix10` use the earlier affine intervention. `dense5`, `alt5`, `R058x5` and `R059x5` affect five layers.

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

The verifier reconstructs all 311 scores and the question-level sign-flip distributions from 7,280 graded observations. It matches each mathematical output to the digest recorded on the server. With `--math` it also reproduces those outputs byte for byte. The reference archive preserves the original identifiers, comments and serialized keys verbatim for this check.

The [intervention code](methods/) includes the affine rule, pair selector, synthetic control and tensor checks. With PyTorch available, run `python3 -B methods/test_pairs.py` for the algebra and masking tests. The recorded model runs are not repeated. The published observations omit generated free text and output token IDs. They support reaggregation and paired analysis. Independent regrading requires a new inference run.

## Attribution

Use [CITATION.cff](CITATION.cff) or [BibTeX](CITATION.bib). The [license](LICENSE) distinguishes the papers and dataset from the research software.

Stephane LEOPOLD and AI assisted
