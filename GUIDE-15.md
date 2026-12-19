# Study 15 | Reading and writing with a smaller cache

The mixed cache met the one-point equivalence criterion for short reading. The long files yielded identical scores, with enough precision for a five-point claim. We could not establish one-point equivalence on those files or on free writing.

[Primary protocol](studies/15/PROTOCOL.md) · [Supplement](studies/15/SUPPLEMENT.md) · [Results and runtime](studies/15/summary.json) · [Download the writing comparison](studies/15/writing.html)

## What changed on the server?

Both RTX PRO 6000 Blackwell 96 GB servers ran [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) with unchanged BF16 weights, greedy decoding and a 16 GiB KV allocation. Fixed kept eight evenly spaced layers in BF16 and stored the other 40 in INT8 with scales per token and head. Measured KV storage per token fell **40.36%**, from 98,304 to 58,624 bytes. Usable capacity rose from 174,720 to 292,992 token slots shared across requests. This experiment measured answer quality. It provides no speed estimate.

## Paired reading results

The table gives every passage or assembled file equal weight. The change is Fixed minus BF16 in percentage points.

| Input | Units | BF16 | Fixed | Change | Marginal 95% interval | Prespecified margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short articles | 1,389 | 92.50% | 92.34% | -0.162 | [-0.570, +0.233] | ±1 met |
| Files of 33,260 to 41,667 tokens | 160 | 85.16% | 85.16% | 0.000 | [-3.005, +3.005] | ±5 met |

- [Short reading](studies/15/short.csv) covers 4,883 questions from [RACE validation](https://huggingface.co/datasets/ehovy/race/tree/2fec9fd81f1dc971569a9b729c43f2f0e6436637/all). We excluded four items with repeated choices before inference. BF16 answered 4,522 correctly and Fixed answered 4,515. Both reached the output limit on the same item. Both received zero credit. Grouping near matches or excluding overlap with the earlier test preserved the one-point conclusion.
- [Long reading](studies/15/packet.csv) reuses 640 of those questions, four per assembled file. Additional unlabeled passages served as context only. Each policy answered 545 correctly. Fixed gained seven answers and lost seven. Asked individually, the same items yielded 584 correct for BF16 and 582 for Fixed. Length, response format and question count change together. Keep the two analyses separate.

The [bounded analysis](studies/15/bounded.py) tests both directions at 0.025 for each primary claim and requires at least 60% BF16 accuracy. It assumes independent units within each comparison. The four answers in a file count as one unit. At least 460 independent units would be needed to demonstrate ±1 point by this rule even with perfect agreement. The assembled files cannot settle that question for natural long documents.

## Writing and source fidelity

[All 96 written answers](studies/15/writing.csv) reached a natural stop. The short replies ranged from 111 to 177 tokens. The reports ranged from 779 to 1,171. Two blinded AI readers assessed each reply. A joint flag records agreement on a consequential invention or reversal. Readers disagreed on six replies and may share systematic biases.

| Genre, 24 requests each | BF16 strict passes | Fixed strict passes | BF16 joint flags | Fixed joint flags |
| --- | ---: | ---: | ---: | ---: |
| Short prose | 3 | 3 | 7 | 11 |
| Reports | 1 | 1 | 12 | 13 |

The [automatic checks](studies/15/METHODS.md) penalize missing phrases, altered headings and copied wording. In report 07 both policies wrote “35 confirmed comments”, which failed the literal check for “35 comments”. The [blind reviews](studies/15/REVIEWS.md) address meaning separately. Each observation moves a group rate by 4.17 points. These results remain exploratory.

The [supplement](studies/15/supplement.csv) reused 12 natural inputs from [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9) already tested in Study 14. They ranged from 33,587 to 39,528 tokens. All 24 responses exceeded 512 tokens. Both configurations selected the correct final answer on the same seven documents. Of 24 excerpt slots per policy, 11 matched the source for BF16 and eight for Fixed. Each policy met the combined choice, layout, length and source criterion on one document. Matching a source phrase cannot establish that the explanation is sound.

## Reproduce the analysis

From the repository root, run the following command using Python 3.11 or later. It uses only the standard library.

~~~sh
python3 -B verify_15.py
~~~

The [verifier](verify_15.py) recomputes reading scores, interval bounds, margin decisions and sensitivity checks from paired grades. It also checks cache arithmetic, reruns the [writing grader](studies/15/generation15.py) on the original fictional briefs and reconciles excerpt indicators. Download the HTML comparison and open it locally to inspect every writing pair.

In the tables, native denotes BF16 and fixed denotes mixed precision. The hashed ref column links a file item to the short question ID. The doc column identifies the scoring unit. Each packet row repeats its file's prompt length. The two writing reviewers' flags are stored separately. Third-party source passages, answer keys and model responses to third-party material are omitted. The public verification covers the published measurements and grades. Independent inference or regrading of third-party answers would require the original data and model.

Stephane LEOPOLD and AI assisted
