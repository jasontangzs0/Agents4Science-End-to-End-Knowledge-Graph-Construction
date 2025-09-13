# Information Extraction (IE) System

This directory contains the implementation of **Stage 2: Information Extraction (IE)** from the knowledge graph construction pipeline described in `problem.md`.

## What's Been Implemented

### 🎯 Core Components

1. **`ie_pipeline.py`** - Main IE pipeline orchestrator
2. **`entity_extractor.py`** - Hybrid entity extraction (rule-based + LLM fallback)
3. **`relation_extractor.py`** - Hybrid relation extraction (pattern matching + LLM fallback)
4. **`ie_config.py`** - Configuration for IE parameters and patterns
5. **`extracted_entities.json`** - Output file for extracted entities (generated after running)
6. **`extracted_relations.json`** - Output file for extracted relations (generated after running)
7. **`ie_results.json`** - Combined IE results (generated after running)

### 🚀 How to Run

```bash
# Navigate to IE directory
cd information_extraction

# Run IE on FULL dataset (5,000+ documents)
python run_full_ie.py

# Run IE on sample dataset (100 documents)
python ie_pipeline.py

# Test individual components
python entity_extractor.py
python relation_extractor.py

# View configuration
python -c "from ie_config import print_config; print_config()"
```

### 📋 What It Does

The system performs **efficient** information extraction by:

1. **Rule-Based Entity Extraction**: 
   - Comprehensive pattern matching for all entity types (fast, free)
   - Enhanced patterns for financial domain coverage
   - Uses ontology concept types as extraction targets
   - No LLM calls for maximum cost efficiency

2. **Pattern-Based Relation Extraction**:
   - Pattern matching for all relation types (fast, free)
   - Enhanced patterns for comprehensive relationship coverage
   - Uses ontology relation types as extraction targets
   - No LLM calls for maximum cost efficiency

3. **Full Dataset Processing**: 
   - Can process ALL 5,000+ documents in the FiQA dataset
   - Memory-efficient chunk processing
   - Checkpointing for resumable processing
   - Progress reporting and time estimation

4. **Zero-Cost Processing**:
   - Rule-based extraction for 100% of cases
   - No LLM calls - completely free processing
   - Maximum cost efficiency for full dataset processing

### 💰 Cost Optimization Features

- **Zero-Cost Processing**: No LLM calls - completely free extraction
- **Full Dataset Support**: Can process all 5,000+ documents efficiently
- **Memory Management**: Chunk processing to handle large datasets
- **Checkpointing**: Resume processing from interruptions
- **Batch Processing**: Groups documents for efficient processing
- **Enhanced Patterns**: Comprehensive rule-based patterns for financial domain
- **Pattern Matching**: Pre-defined patterns for all financial entities and relations

### 📊 Output Format

The system generates three output files:

#### `extracted_entities.json`
```json
[
  {
    "document_id": 0,
    "text_length": 1250,
    "entities": {
      "ORGANIZATION": [
        {
          "text": "Apple Inc.",
          "start": 0,
          "end": 9,
          "concept_type": "ORGANIZATION",
          "confidence": 0.9,
          "extraction_method": "rule_based"
        }
      ]
    },
    "entity_count": 15,
    "concept_types_found": ["ORGANIZATION", "FINANCIAL_INSTRUMENT"]
  }
]
```

#### `extracted_relations.json`
```json
[
  {
    "document_id": 0,
    "text_length": 1250,
    "relations": [
      {
        "subject": "Apple Inc.",
        "relation": "owns",
        "object": "iPhone",
        "subject_type": "ORGANIZATION",
        "object_type": "FINANCIAL_PRODUCT",
        "confidence": 0.8,
        "extraction_method": "pattern_based"
      }
    ],
    "relation_count": 8,
    "relation_types_found": ["owns", "regulates", "pays"]
  }
]
```

### 🔧 Technical Details

- **Entity Extraction**: Rule-based patterns + LLM fallback
- **Relation Extraction**: Pattern matching + LLM extraction
- **Corpus**: FiQA financial Q&A dataset (intelligently sampled)
- **Processing**: Batch processing with rate limiting
- **Ontology**: Uses conceptual framework from Stage 1
- **Output**: Structured JSON with entities and relations ready for Stage 3

### ⚙️ Configuration Options

Edit `ie_config.py` to customize:

```python
# Processing Configuration
PROCESSING_CONFIG = {
    "batch_size": 10,           # Documents per batch
    "batch_delay": 1,           # Delay between batches (seconds)
    "max_text_length": 4000,    # Max text length per batch
}

# Entity Extraction Configuration
ENTITY_CONFIG = {
    "use_rule_based": True,     # Use rule-based extraction
    "use_llm_fallback": True,   # Use LLM for complex cases
    "confidence_threshold": 0.7, # Confidence threshold for rule-based
    "max_entities_per_doc": 50, # Max entities per document
}

# Relation Extraction Configuration
RELATION_CONFIG = {
    "use_pattern_matching": True,    # Use pattern matching
    "use_llm_extraction": True,      # Use LLM for complex relations
    "max_relations_per_doc": 30,     # Max relations per document
    "relation_confidence_threshold": 0.6, # Confidence threshold
}
```

### 🎯 Rule-Based Patterns

The system includes pre-defined patterns for common financial entities:

- **Financial Institutions**: "Bank", "Credit Union", "Financial", "Investment"
- **Organizations**: "Inc.", "Corp.", "LLC", "Ltd."
- **Government Agencies**: Acronyms like "IRS", "SEC", "FDA"
- **Financial Instruments**: Stock tickers, bond patterns, fund names

### 📈 Next Steps

This extracted information serves as the foundation for:
- **Stage 3**: Entity Resolution (ER) - Resolve duplicate mentions
- **Stage 4**: Knowledge Graph Assembly - Build the final graph
- **Stage 5**: Benchmarking Framework - Create evaluation metrics
- **Stage 6**: Question Answering - Test the knowledge graph

The extracted entities and relations provide the raw material needed for all subsequent pipeline stages.
