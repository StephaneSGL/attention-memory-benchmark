# Study 15 | Cache precision and answer quality

The two private inference jobs compare the original Qwen3-30B-A3B-Instruct-2507 with BF16 KV throughout against the same weights with per-token, per-head INT8 KV on 40 layers. The remaining layers keep BF16 at indices 3, 9, 15, 21, 27, 33, 39 and 45. Both arms reserve 16 GiB for KV and use greedy decoding, identical requests, disabled prefix caching and the same vLLM image. No training, tuning, retries, intermediate decisions or speed comparisons. Require both complete manifests and verified live tensor layouts for a confirmatory reading result.

## Primary comparisons

1. Test equivalence within one percentage point on RACE validation. Exclude the four rows with repeated normalized choices before inference. Grade the 4,883 other answers against their keys. Each of the 1,389 distinct passages has equal weight. Repeat the analysis with near matches clustered and with flagged overlaps with the earlier test removed as sensitivity checks.
2. Test the earlier five-point margin separately above 32,768 prompt tokens. Also report the one-point result. Each of 160 assembled contexts has four target articles at different depths and several additional articles. Score the fraction correct per context. Use the context as one unit. No exact article is reused across contexts. The 640 validation questions also appear in the short comparison. Show accuracy on those same items when presented alone. Context length, response format and question count change together. Keep the two experiments separate.

Source data come from [RACE](https://huggingface.co/datasets/ehovy/race/tree/2fec9fd81f1dc971569a9b729c43f2f0e6436637/all). The extra passages come from the article column of the training split, solely as reading material. The construction excludes exact and flagged near matches with validation. The assembled contexts are a reading stress test. Natural long documents in Study 14 remain a distinct population.

One uppercase answer per item is required. Allow whitespace and optional commas between the four letters in a context. Invalid responses and cutoffs fail all associated items. Encode each independent unit as its Fixed minus BF16 accuracy difference d in [-1,1]. For margin m as a fraction and n units, use the larger of the two ratios (1 - 0.8 m)^n / product(1 ± 0.8 d). Cap at one. Under independent draws with mean at or outside the corresponding boundary the reciprocal has expectation at most one by factorization and arithmetic-geometric mean. Markov's inequality gives a valid directional test. Reject both directions at 0.025 for each primary claim, controlling familywise error at 0.05 by Bonferroni. Also require at least 60 percent observed BF16 accuracy in that comparison. Report marginal intervals with at least 95 percent coverage under these assumptions. The sample is fixed and representativeness remains an assumption. With 160 units even perfect agreement cannot certify one point by this rule.

## Writing

Use 24 original short briefs and 24 original four-section reports with natural stopping and output limits of 512 and 1,536 tokens. Follow METHODS.md for scoring. Preserve outputs, EOS-inclusive token counts, format and length failures, factual anchors, repetition and cutoffs. Report the two groups separately with blinded AI reading as a qualitative check when available. No equivalence test on prose. The inputs here are short. There is no joint claim about extensive writing from long documents.

Stephane LEOPOLD and AI assisted
