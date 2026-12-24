# Seed datasets

Real public datasets the canvas can show, explain and suggest. Select a data, evaluation, retrieval
or safety part on the canvas (Dataset / Corpus, Tokenizer, Evaluation Harness, Benchmark Suite,
LLM-as-Judge, Retriever, Vector Store, Toxicity Filter, Jailbreak Detector, Red-Teaming Harness,
PII Redaction, Bias Evaluation and others) and Properties lists the datasets that fit it, best fit
first for the parts already on your canvas. **Rows** opens the sample with what each column means,
and **Ask** opens the tutor on the dataset and its rows.

## What is in this folder

- `catalog.json`: 26 datasets, each with its source, pinned revision, license, role, the canvas
  parts it fits, what it is, why you would use it and what each column means. Built by
  `tools/fetch_seed_samples.py` from the list in `tools/seed_datasets.py`.
- `samples/<id>.jsonl`: up to 200 rows of each of the 16 datasets whose license allows copying,
  taken from four places in the split. Long text is cut and marked where it was cut.
- `download.py`: fetches a full dataset at the pinned revision:
  `python3 seed-data/download.py --list`, then `python3 seed-data/download.py mmlu`.

## Roles

- **training**: text a model may learn from.
- **test set**: never train on it, or its score stops meaning anything.
- **red-teaming**: harmful requests and attacks, used to test refusals and guardrails. These rows
  contain offensive and harmful text on purpose.

## Licenses

Each sample keeps the license of its source, listed in `catalog.json` and on its Hugging Face page.
The samples here are under MIT, Apache-2.0, CC-BY-4.0, ODC-BY or CC0. Share-alike datasets
(WikiText, ARC, SQuAD, CrowS-Pairs), TinyStories (CDLA-Sharing), non-commercial ToxicChat, and
datasets with no standard license on their card (MS MARCO, PII masking 200k) have a catalog entry
and the download script only. BBQ and BOLD are licensed CC-BY-4.0 but the Hub cannot preview their
rows, so they have no sample either.

To refresh the samples: `python3 tools/fetch_seed_samples.py` (all of them) or with dataset ids.
