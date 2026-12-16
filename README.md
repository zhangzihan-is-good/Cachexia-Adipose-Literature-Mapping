# Cachexia Adipose Literature Mapping

This repository contains the code and derived JSON data used for literature mapping in the manuscript:

> **Tumour-driven cellular reprogramming of adipose lipid metabolism in cancer cachexia**

The article was published online in *Cellular & Molecular Biology Letters* on 15 December 2026 and is available open access.

## Repository contents

### `cluster.py`

`cluster.py` is used to process locally supplied literature text and generate JSON files containing derived numerical representations for downstream analysis.

The original source texts are not included in this repository because they may be protected by copyright. Users who wish to regenerate the JSON files should obtain the relevant texts independently and ensure that their use complies with the applicable licenses and terms. Precomputed JSON files are provided to support reproducibility without redistributing the original text.

### `embed_vis.py`

`embed_vis.py` loads the JSON data and performs the unsupervised clustering and two-dimensional visualization used in the literature-mapping workflow.

Run the analysis with:

```bash
python embed_vis.py
```

## Citation

*Tumour-driven cellular reprogramming of adipose lipid metabolism in cancer cachexia*. *Cellular & Molecular Biology Letters* (2026). DOI: [10.1186/s11658-026-01067-8](https://doi.org/10.1186/s11658-026-01067-8).

## License

The original source code is released under the [MIT License](LICENSE).
