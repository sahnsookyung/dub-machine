# Benchmark corpora and promotion

`corpus.example.json` documents the input schema. It uses placeholder paths
because perceptual evaluation requires authorized source dialogue and consented
actor references.

## Tiers

| Tier | Minimum | Required coverage |
|---|---:|---|
| smoke | 30 lines | all six Korean/English/Japanese directions and each installed route under test |
| development | 150 lines | all directions, at least three actors, noise, names, code-switching, difficult timing, and delivery styles |
| held-out | 120 untouched lines | all proposed promotion cells and at least three blinded raters per comparison |

The development target may be expanded to 300 lines. Keep held-out lines sealed
until prompts, model revisions, and promotion hypotheses are frozen.

```bash
uv run dub-benchmark corpus.json \
  --output benchmark-output \
  --backend local \
  --tier smoke
```

Every run records the exact route, prompt, revision, reference, seed, artifacts,
duration error, ASR/alignment QA, prosody, identity/leakage checks, resource
failures, and output. Demo signals validate engineering behavior only.

For blinded held-out comparison, collect `PromotionObservation` records containing
the randomized choice, primary/meaning/actor-identity deltas, safety result, OOM,
and cancellation/recovery result. Evaluate them through
`POST /api/benchmark-comparisons` or the benchmark library. Promotion requires:

- At least 120 unique held-out lines.
- Three independent raters for every line/comparison.
- Pairwise-preference 95% lower confidence bound above 50%.
- Positive primary-dimension 95% lower bound.
- Meaning and actor identity non-inferiority.
- No safety failure or OOM.
- Successful cancellation/recovery.

Promotion is per language direction and delivery style. A failed or missing cell
keeps the incumbent.
