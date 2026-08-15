# Cachexia Adipose Literature Mapping

This repository contains the code and derived JSON data used for literature mapping in the manuscript:

> **Tumour-driven cellular reprogramming of adipose lipid metabolism in cancer cachexia**

The manuscript is currently under peer review. Additional methodological details, analyses, and interpretation will be disclosed in the published article. This repository will be updated after publication.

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

The complete citation and DOI will be added after publication.

## License

The original source code is released under the [MIT License](LICENSE).
