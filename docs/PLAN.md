# Public release plan

1. Inspect the L40 `model/cgie` source, prompts, configs, environment requirements, and sample provenance.
2. Extract only source needed for the CGIE workflow; remove bytecode, machine paths, run logs, private manifests, credentials, and dataset files.
3. Adapt configuration and launch instructions for a clean checkout; provide a small synthetic dry-run/example so users can validate installation without ImageNet or paid inference.
4. Add environment matrix and exact L40-reported settings; label provider/model access and GPU memory requirements clearly.
5. Include only the text sibling example; do not redistribute licensed dataset images.
6. Review repository contents for secrets, private paths, and accidental data; verify setup and entrypoint in a clean environment.
7. Publish the curated project separately from the source experiment repository.
