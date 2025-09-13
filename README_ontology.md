# Ontology Induction System

This directory contains the implementation of **Stage 1: Ontology Induction** from the knowledge graph construction pipeline described in `problem.md`.

## What's Been Implemented

### 🎯 Core Components

1. **`run_ontology_induction.py`** - Main ontology extraction system with cost optimization
2. **`ontology_config.py`** - Configuration file for sampling and processing parameters
3. **`openrouter_llm_interaction.py`** - LLM client for OpenRouter API
4. **`download_dataset.py`** - FiQA dataset loader
5. **`demo_cost_optimization.py`** - Cost optimization analysis and demonstration
6. **`financial_ontology.json`** - Output ontology file (generated after running)

### 🚀 How to Run

```bash
# Activate virtual environment
source venv/bin/activate

# Run ontology induction (with optimized sampling and batch processing)
python run_ontology_induction.py

# View configuration
python -c "from ontology_config import print_config; print_config()"

# See cost optimization analysis
python demo_cost_optimization.py
```

### 📋 What It Does

The system performs **cost-optimized** LLM-driven ontology creation by:

1. **Intelligent Sampling**: Uses diverse sampling to select representative documents (not every row!)
2. **Batch Processing**: Processes multiple documents per LLM call to reduce API costs
3. **Concept Extraction**: Uses LLM to identify financial entities and concepts
4. **Relation Extraction**: Finds relationships between concepts
5. **Entity Categorization**: Classifies concepts into entity types:
   - ORGANIZATION (companies, institutions)
   - FINANCIAL_INSTRUMENT (stocks, bonds, funds)
   - FINANCIAL_CONCEPT (interest rates, dividends, taxes)
   - CURRENCY (USD, EUR, Bitcoin)
   - PERSON (individuals, CEOs)
   - LOCATION (places, markets)
   - REGULATION (laws, rules)
   - METRIC (measurements, indicators)

### 💰 Cost Optimization Features

- **Smart Sampling**: Only processes 15 representative documents instead of all 5,000+
- **Batch Processing**: Groups 3 documents per LLM call (reduces API calls by ~67%)
- **Diverse Sampling**: Ensures coverage across different document types and lengths
- **Configurable Parameters**: Easy to adjust sample size, batch size, and strategies

### 📊 Output Format

The system generates `financial_ontology.json` with:

```json
{
  "concepts": ["Apple Inc.", "interest rate", "SEC", ...],
  "relations": [
    ["Apple Inc.", "pays", "dividend"],
    ["SEC", "regulates", "stock market"],
    ...
  ],
  "entity_types": {
    "ORGANIZATION": ["Apple Inc.", "SEC", "Goldman Sachs"],
    "FINANCIAL_CONCEPT": ["interest rate", "dividend", "tax"],
    ...
  },
  "metadata": {
    "corpus_size": 8,
    "concept_count": 45,
    "relation_count": 23,
    "entity_type_count": 8,
    "extraction_timestamp": "2025-01-09 12:34:56",
    "extraction_method": "LLM-based with OpenRouter"
  }
}
```

### 🔧 Technical Details

- **LLM Model**: Llama 3.3 70B via OpenRouter API
- **Corpus**: FiQA financial Q&A dataset (intelligently sampled)
- **Processing**: Batch processing with rate limiting and cost optimization
- **Sampling Strategies**: Random, Diverse, Representative
- **Configuration**: Fully configurable via `ontology_config.py`
- **Output**: Structured JSON ontology ready for next pipeline stage

### ⚙️ Configuration Options

Edit `ontology_config.py` to customize:

```python
# Sampling Configuration
SAMPLING_CONFIG = {
    "sample_size": 15,           # Number of documents to sample
    "sampling_strategy": "diverse",  # "random", "diverse", or "representative"
}

# Processing Configuration  
PROCESSING_CONFIG = {
    "batch_size": 3,             # Documents per batch
    "batch_delay": 2,            # Delay between batches (seconds)
    "max_text_length": 3000,     # Max text length per batch
}
```

### 📈 Next Steps

This ontology serves as the foundation for:
- **Stage 2**: Information Extraction (IE)
- **Stage 3**: Entity Resolution (ER) 
- **Stage 4**: Knowledge Graph Assembly
- **Stage 5**: Benchmarking Framework
- **Stage 6**: Question Answering Evaluation

The extracted ontology provides the conceptual framework needed for all subsequent pipeline stages.
