# Propose MillionTrees TreePolygons for Hugging Face Community Evals

Start with one leaderboard: the **supervised TreePolygons v0.25
out-of-distribution test split**, ranked by mask AP40 on the 0–1 scale.
Use the [MillionTrees evaluator](https://milliontrees.idtrees.org/en/latest/evaluation.html)
and link to the [published runs and their settings](https://milliontrees.idtrees.org/en/latest/leaderboard.html#results).

## Register the benchmark

1. In a maintainer-owned Hugging Face dataset repository, publish the held-out
   test set as `default` / `test`. Use `TreePolygonsDataset(version="0.25",
   split_scheme="out-of-distribution", include_unsupervised=False)` and
   `get_subset("test")` as the reference. Check that the Hub export has
   the same tiles, annotations, and evaluation metadata as that subset.
2. Confirm redistribution terms and preserve attribution for each source
   using the [upstream license guidance](https://milliontrees.idtrees.org/en/latest/licenses.html).
   If any source needs to be omitted, use a different task ID and recompute
   the scores on that subset.
3. Copy [`eval.yaml`](eval.yaml) to the root of the Hub dataset and
   request inclusion in the
   [OpenEvals benchmark thread](https://huggingface.co/spaces/OpenEvals/README/discussions/2).

## Submit published results

After registration, use [community result PRs](https://huggingface.co/docs/hub/eval-results#community-contributions)
to report AP40 from the matching MillionTrees runs. Pin the Hub dataset
revision and link to the source run and its settings. Attach each score to
the exact model or pipeline evaluated; the CanopyRS DINO + SAM3 score
belongs to the combined pipeline. These are externally evaluated results.
