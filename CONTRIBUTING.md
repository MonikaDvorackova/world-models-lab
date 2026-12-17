# Contributing to the research code

Start with [RESEARCH.md](RESEARCH.md). Independent reproduction, negative results, bug reports and narrowly scoped extensions are welcome.

1. Open a replication issue or discuss a proposed change before large experiments.
2. Fork and create a branch. Record the base commit and exact environment.
3. Keep original results and test data intact. Put new results in a separate location; include the config, seed, raw outputs and summary, including failures.
4. Add focused regression tests for code changes. Run the existing tests and relevant experiment. Do not select only favorable seeds or tune on the final evaluation split.
5. In your pull request, state the question, protocol, baseline, result, limitations and any new dependencies or data/model licenses.

Use the project's citation metadata for the exact revision and acknowledge upstream models, datasets and dependencies separately. Only contribute material you have permission to share. Do not include secrets or private data. Contributions to the project's own software code are under its MIT license; third-party material retains its applicable terms.
