# CGIE expected behavior

1. Resolve each fine class to a non-vague parent category and preserve the fine class identity in all later prompts.
2. Describe each real image in one sentence containing the unchanged fine class and parent category, action/state, instance features, and scene.
3. For each target record, randomly select a different class with the same parent and one of its real training images as sibling context.
4. Extend the target description using the sibling description as semantic inspiration. Keep target-defining features; never transfer the sibling's anatomy, shape, surface features, or class identity.
5. Edit with two images. Image 1 is the target identity anchor. Image 2 contributes only physically compatible context. Do not collage or replace the target subject.
6. Score the candidate against `A photo of a <class> (<parent>).` using normalized CLIP image/text embeddings. The thesis setting accepts scores >= 0.22.
7. Rejected candidates do not enter the training set. Re-extend the description and regenerate until the per-class target is met or an explicitly configured retry/budget limit is reached.
8. Add generated images only to the training manifest. Preserve validation/test examples and define Head/Medium/Tail from original counts.
9. Save stage outputs and provenance so interrupted work can resume without silently changing inputs or configuration.

## Thesis example

Target: oystercatcher (bird), originally on a rocky shore. Sibling context: little blue heron (bird), standing in shallow water. The extension changes the target to wading through tidal water while retaining the oystercatcher's black-and-white plumage and orange-red bill. The editor receives both images and must exclude the heron subject. A candidate is accepted only after the class-center CLIP gate.

## Reproduction settings reported in Chapter 3

Qwen3-VL-8B-Instruct for parent semantics/image descriptions; DeepSeek-V4-Flash at temperature 0.7 for description extension; FLUX.2 Klein 4B in BF16, 4 steps, guidance 1.0, 256x256 for image editing; CLIP threshold 0.22; target count 100 per class. The thesis reports 8-GPU parallel generation, about 5 hours, 34,347 synthetic images, and a 97.32% five-round pass rate. These are reported experimental results, not a promise for arbitrary hardware or API quotas.
