# Licensing

Different terms apply to different files of this repository. Every file belongs to one class below.

| Class | Paths | Terms |
|---|---|---|
| Code, documentation and configuration | `pmc_pair_retrieval/**`, `configs/**`, `README.md`, `LICENSE`, `LICENSING.md`, `CITATION.cff`, `SHA256SUMS`, `WEIGHTS_SHA256SUMS`, `requirements.txt`, `environment.yml`, `.gitattributes`, `.gitignore` | MIT license in [`LICENSE`](LICENSE) |
| Data files and results | `data/**`, `results/controls_v1.csv`, `results/results.json`, `results/results.md`, `results/multiseed/**`, `results/per_query/**`, `results/rankings/**`, `results/figures/captions.tex`, `results/figures/figure_pages.tex`, `results/figures/manifest.json`, `results/figures/source_data/examples.csv`, `results/figures/source_data/overall_metrics.csv`, `results/figures/source_data/paired_differences.csv`, `results/figures/source_data/per_query.csv`, `results/figures/source_data/per_query_change.csv`, `results/figures/source_data/subgroups.csv` | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0) |
| Revised results | `results/recall_v2.0.0.csv` | CC BY 4.0 for measurements. Incorporated dataset content retains [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Weights | `weights/**` | MIT license in [`weights/LICENSE`](weights/LICENSE), which keeps Microsoft's notice for BiomedCLIP |
| Third-party material | `results/figures/*.pdf`, `results/figures/image_references.tex`, `results/figures/source_data/image_credits.csv`, `THIRD_PARTY_NOTICES.md` | The terms recorded for each item. See "Third-party material" |

A path that is not in this table is covered by none of these licenses.

## What `LICENSE` covers

`LICENSE` holds the standard MIT text. In this repository, its words "this software and associated documentation files"
mean the files of the first class and no others. It grants no license for the data files, the results or the
third-party material. The weights have their own MIT license file, `weights/LICENSE`.

## Data files and results

The original v1 data files and experimental results are released under the Creative Commons Attribution 4.0 International license, to the
extent that the authors hold copyright or similar rights in them. Legal code:
https://creativecommons.org/licenses/by/4.0/legalcode

Attribute the PMC-PaIR dataset and its authors as listed in [`CITATION.cff`](CITATION.cff), and indicate any
modifications, as the license requires. The bundled split belongs to [version 1](https://doi.org/10.5281/zenodo.23439169).

The revised counts summarize [version 2.0.0](https://doi.org/10.5281/zenodo.25449144) results for the test queries.
The complete [PMC-PaIR 2.0.1](https://doi.org/10.5281/zenodo.25866593) collection, including its images and captions,
is licensed under CC BY-NC-SA 4.0. Credit Guy Shmueli and Tom Hope, identify the edition and describe any changes.
For images and captions follow `attribution.csv` and `LICENSE.md` in that deposit.

## Weights

`weights/image_to_image.safetensors` and `weights/image_text_to_image.safetensors` are the two weight files.
`weights/*.json` are their sidecars. The weight files are not stored in Git, so a clone does not contain them (see
"Released weights" in `README.md`).

These files are released under the MIT license in `weights/LICENSE`. The weight files are fine-tuned from Microsoft's
BiomedCLIP, and `weights/LICENSE` keeps Microsoft's copyright and license notice, as Microsoft's MIT license requires
for copies and substantial portions. `THIRD_PARTY_NOTICES.md` also quotes the statements on use that Microsoft gives for
pretrained BiomedCLIP.

The weights were fine-tuned on the PMC-PaIR v1 training split. Its `withheld.csv` records the files withheld from
the original distribution. The MIT license covers the weights to the extent of the authors'
rights and grants no rights in the training images.

## Third-party material

The v1 `licenses.csv` contains errors, including omitted noncommercial conditions. Its historical flags and the
figure selection flags do not establish permission for new uses. Consult the applicable deposit and source credits.

The six `results/figures/retrieval_example_*.pdf` files reproduce 55 of these images. Each image keeps the license
recorded for it in `results/figures/source_data/image_credits.csv`. All eight PDF files in `results/figures/` embed
subsets of Arial. In these PDF files, everything other than the reproduced images and the embedded fonts has the terms
of the results (CC BY 4.0).

`image_credits.csv` and `image_references.tex` quote the copyright notices of the source articles. Quoted text stays with
its source, and the rest of these two files has the terms of the results (CC BY 4.0). `THIRD_PARTY_NOTICES.md` quotes
Microsoft's license notice and model cards, which stay with Microsoft.

The files of the pretrained models and the Python packages in `requirements.txt` are not in this repository. They are
downloaded or installed separately, under their own terms.

## Quotations and copied values

Quoted text keeps the terms of its source wherever it appears, including the quotations from the BiomedCLIP model card
in `README.md`. The blocks of `README.md` between `BEGIN compare:` and `END compare:` markers copy values from the
results. Those values have the terms of the results (CC BY 4.0).
