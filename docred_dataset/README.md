# DocRED Dataset Pipeline

This directory contains a complete pipeline for working with the DocRED (Document-level Relation Extraction Dataset) from [Hugging Face](https://huggingface.co/datasets/thunlp/docred).

## Dataset Overview

DocRED is a large-scale document-level relation extraction dataset constructed from Wikipedia and Wikidata. It features:

- **101,873 documents** in the train_distant split
- **Document-level relations** that require reading multiple sentences
- **Named entity recognition** and relation extraction annotations
- **Complex inter-sentence relations** that cannot be handled by traditional sentence-level methods

## Dataset Statistics

Based on the processed data:

- **Total Documents**: 101,873
- **Average Sentences per Document**: 8.13
- **Average Entities per Document**: 19.29
- **Average Relations per Document**: 14.78

## Data Structure

Each document contains:

- `title`: Document title
- `sents`: List of sentences, where each sentence is a list of tokens
- `vertexSet`: List of entities with:
  - `name`: Entity name
  - `pos`: Position indices in the document
  - `sent_id`: Sentence ID where the entity appears
  - `type`: Entity type (ORG, LOC, PER, TIME, MISC, NUM)
- `labels`: List of relations with:
  - `h`: Head entity index
  - `t`: Tail entity index
  - `r`: Relation ID (e.g., 'P35', 'P27', 'P102')
  - `evidence`: List of sentence IDs providing evidence

## Files

- `download_docred.py`: Main script to load and process the dataset
- `train_distant.json.gz`: Original compressed dataset file
- `train_distant_processed.json`: Processed dataset in JSON format
- `docred_summary_stats.json`: Dataset statistics
- `venv/`: Virtual environment with all dependencies

## Setup and Usage

1. **Activate the virtual environment**:
   ```bash
   source venv/bin/activate
   ```

2. **Run the processing script**:
   ```bash
   python download_docred.py
   ```

3. **The script will**:
   - Load the compressed dataset
   - Display dataset statistics
   - Convert to pandas DataFrames
   - Save processed data as JSON
   - Generate summary statistics

## Dependencies

- `datasets`: Hugging Face datasets library
- `pandas`: Data manipulation
- `fsspec`: File system operations
- `huggingface_hub`: Hugging Face integration
- `json`: JSON processing
- `gzip`: Compressed file handling

## Example Usage

```python
import json
import pandas as pd

# Load processed data
with open('train_distant_processed.json', 'r') as f:
    data = json.load(f)

# Convert to DataFrame
df = pd.DataFrame(data)

# Access first document
doc = data[0]
print(f"Title: {doc['title']}")
print(f"Sentences: {len(doc['sents'])}")
print(f"Entities: {len(doc['vertexSet'])}")
print(f"Relations: {len(doc['labels'])}")
```

## Citation

If you use this dataset, please cite:

```bibtex
@inproceedings{yao-etal-2019-docred,
    title = "{D}oc{RED}: A Large-Scale Document-Level Relation Extraction Dataset",
    author = "Yao, Yuan  and
      Ye, Deming  and
      Li, Peng  and
      Han, Xu  and
      Lin, Yankai  and
      Liu, Zhenghao  and
      Liu, Zhiyuan  and
      Huang, Lixin  and
      Zhou, Jie  and
      Sun, Maosong",
    booktitle = "Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics",
    month = jul,
    year = "2019",
    address = "Florence, Italy",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/P19-1074",
    doi = "10.18653/v1/P19-1074",
    pages = "764--777",
}
```
