# Hand labels: conventions

Each `<owner>__<name>.yaml` lists every measurable claim in that dataset's card, with the verdict SPEC.md's rules give.

- **One entry per claim.** A sentence with two numbers ("25,000 for training, and 25,000 for testing") gives two claims. A table row gives one claim per cell; the `split`/`config` fields say which cell, and `number` gives the cell's value when the quote has several numbers.
- **Identical text is labelled once**, at its first occurrence. Examples are the duplicated "Data Instances" size lines, and field lists repeated across configs with the same wording.
- **Counted as claims:** the YAML `size_categories`; prose counts; split tables; field lists and example records (columns claims); label value lists (label_set); stated file sizes, including "Total amount of disk used" (= original files + memory).
- **Not counted:** task tags, languages, licences, percentages, counts of configs or languages, numbers about other datasets (e.g. source corpora), "??" sizes, the generated `dataset_info` block.
- **Paraphrased names** (e.g. "valid" for validation, "**Tweet**" for column `tweet`) are labelled by meaning, with a `note`.
- **Datasets with no readable claims** (no README, gated, placeholder card) have `claims: []`. The agent should report nothing for them.

## Status

The draft labels were written by the coding assistant (`labelled_by: assistant-draft`) from the label sheets (`python -m cvr label`). The assistant did not run the agent on these datasets, except CIFAR-10, whose label was revised after one run had been seen (noted in that file). Every quote is checked to appear verbatim in the card the agent sees. Every numeric verdict was cross-checked against the rule engine on live data: 185 of 186 agreed, and the remaining one needs `mark_uncheckable`, which the cross-check cannot simulate.

**Before relying on them, a person must review each file and set `reviewed_by`.** The evaluation report warns about unreviewed files.
