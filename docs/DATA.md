# Input and output data

The generation runner starts after the real-image semantic preparation stage. It consumes the parent-category mapping and image descriptions produced by the VLM workflow; this repository includes the prompt definitions and the expected files but does not redistribute ImageNet images or the L40's private dataset cache.

## Required inputs

- `source.class_mapping`: JSON object mapping each numeric class label to a canonical string such as `oystercatcher (bird)`.
- `source.progress`: directory containing `success_gpu*.csv` files. Each row has `label,image_path,description` (CSV quoting required when descriptions contain commas). `image_path` must resolve from the directory in which the runner is invoked.
- `source.descriptions`: original description CSV path retained in the resolved config for provenance.
- `prompt_file`: prompt templates. The included `configs/prompts.json` is derived from the L40 CGIE prompts.
- Real images at every `image_path`. Parent categories must have at least two distinct fine classes for sibling sampling.

The `examples/tiny_data` directory demonstrates the file shape. Run the quick-start command from the repository root. `configs/demo.yaml` uses two synthetic classes sharing a parent and a target count of two.

## Output contract

- `run_dir/logs/step1`: target/father pools and sampling configuration.
- `run_dir/logs/refine_NNN`: each retry round's extended descriptions, generated image metadata, CLIP scores, and reports.
- `run_dir/output/train/<label>/<sample_id>.png`: accepted candidates only.
- `run_dir/output/failed.csv`: latest rejected candidates for review.

The accepted generated images are intended for the training split. Do not add generated images to validation/test data. Determine Head/Medium/Tail groups from original class counts (the thesis uses Head >100, Medium 21–100, Tail ≤20), before adding generated samples.

## Example from Chapter 3

The target is an oystercatcher (`oystercatcher (bird)`) on a rocky shore. A little blue heron (`little blue heron (bird)`) is selected as same-parent context, standing in shallow water. The extension asks for the oystercatcher wading through tidal water while preserving its black-and-white plumage and orange-red bill. The edit uses the heron image for compatible water/setting context and excludes the heron subject. The target subject remains the label anchor.
