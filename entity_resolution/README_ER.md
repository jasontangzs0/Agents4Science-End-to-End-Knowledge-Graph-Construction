# Entity Resolution (ER) - Stage 3

## Overview

The Entity Resolution system resolves duplicate entity mentions across the corpus by clustering similar entities and selecting canonical forms. This stage is crucial for building a clean knowledge graph without duplicate entities.

## 🎯 What It Does

The system performs **intelligent entity resolution** by:

1. **Entity Clustering**: Groups similar entities using string similarity algorithms
2. **Canonicalization**: Selects the best canonical form for each cluster
3. **Resolution Mapping**: Creates mappings from original to canonical forms
4. **Quality Assessment**: Evaluates resolution quality and provides statistics

## 🚀 Quick Start

### Run Entity Resolution

```bash
# Navigate to ER directory
cd entity_resolution

# Run entity resolution on full dataset
python run_entity_resolution.py
```

### Check Configuration

```bash
# View current configuration
python -c "from er_config import print_config; print_config()"
```

## 📋 System Components

### 1. **Entity Resolver** (`entity_resolver.py`)
- Main entity resolution engine
- Implements similarity-based clustering
- Handles canonicalization rules
- Provides comprehensive statistics

### 2. **Configuration** (`er_config.py`)
- Centralized configuration management
- Similarity thresholds per entity type
- Canonicalization rules
- Output settings

### 3. **Pipeline Runner** (`run_entity_resolution.py`)
- Orchestrates the full ER process
- Provides progress monitoring
- Generates comprehensive reports

## 🔧 Configuration Options

### Similarity Thresholds
Different entity types have different similarity thresholds:
- **CURRENCY**: 0.95 (very high - currencies must be nearly identical)
- **FINANCIAL_INSTRUMENT**: 0.9 (high - stock tickers, etc.)
- **FINANCIAL_INSTITUTION**: 0.8 (moderate)
- **ORGANIZATION**: 0.7 (moderate)
- **FINANCIAL_CONCEPT**: 0.6 (lower - concepts can vary more)

### Canonicalization Rules
- **Use Longest Form**: Prefer longer entity names as canonical
- **Prefer Proper Case**: Favor properly capitalized entities
- **Remove Common Suffixes**: Clean up punctuation and suffixes

### Similarity Methods
- **Exact Match**: Perfect string matches (weight: 1.0)
- **Jaccard Similarity**: Word overlap similarity (weight: 0.3)
- **Levenshtein Distance**: Edit distance similarity (weight: 0.4)
- **Cosine Similarity**: Vector-based similarity (weight: 0.3)

## 📊 Output Files

The system generates several output files:

### 1. **entity_clusters.json**
Contains all entity clusters with:
- Canonical entity information
- All entities in each cluster
- Cluster metadata and statistics

### 2. **resolution_mapping.json**
Maps original entity text to canonical forms:
```json
{
  "Apple Inc.": "Apple",
  "Apple Corporation": "Apple",
  "apple": "Apple"
}
```

### 3. **er_statistics.json**
Comprehensive statistics including:
- Total entities processed
- Number of clusters created
- Resolution rates by entity type
- Processing time and performance metrics

### 4. **er_results.json**
Combined results file with all information.

## 🎯 Key Features

### **Intelligent Clustering**
- **Similarity-Based**: Uses multiple string similarity algorithms
- **Type-Aware**: Different thresholds for different entity types
- **Configurable**: Easily adjustable similarity thresholds

### **Smart Canonicalization**
- **Rule-Based**: Applies domain-specific canonicalization rules
- **Quality-Based**: Considers confidence scores and text quality
- **Consistent**: Ensures consistent canonical forms across the corpus

### **Comprehensive Analysis**
- **Statistics**: Detailed statistics on resolution performance
- **Quality Metrics**: Cluster quality and resolution accuracy
- **Performance Tracking**: Processing time and efficiency metrics

### **Flexible Configuration**
- **Entity-Type Specific**: Different settings for different entity types
- **Method Selection**: Choose from multiple similarity methods
- **Threshold Tuning**: Fine-tune similarity thresholds

## 📈 Expected Results

Based on the Information Extraction results:
- **Input**: ~22,780 entities from 5,500 documents
- **Expected Clusters**: ~15,000-18,000 clusters (estimated)
- **Resolution Rate**: ~70-80% of entities resolved into clusters
- **Processing Time**: ~2-5 minutes (depending on system)

## 🔍 Example Output

```
📋 Entity Resolution Results
==================================================
📊 Statistics:
   - Total Entities: 22,780
   - Total Clusters: 16,542
   - Entities Resolved: 18,234
   - Processing Time: 3.2s
   - Resolution Rate: 80.0%

🏷️  Entity Type Distribution:
   FINANCIAL_INSTITUTION: 5,500 entities
   FINANCIAL_INSTRUMENT: 5,500 entities
   GOVERNMENT_AGENCY: 5,500 entities
   FINANCIAL_CONCEPT: 3,358 entities
   ORGANIZATION: 1,100 entities

🔗 Cluster Size Distribution:
   Size 2: 8,234 clusters
   Size 3: 4,521 clusters
   Size 4: 2,156 clusters
   Size 5: 1,631 clusters
```

## 🚀 Next Steps

After Entity Resolution, the system is ready for:
- **Stage 4**: Knowledge Graph Assembly
- **Stage 5**: Benchmarking Framework
- **Stage 6**: Evaluation via Question Answering

## 🛠️ Technical Details

### **Similarity Calculation**
The system uses a weighted combination of multiple similarity methods:
1. **Exact Match**: Perfect string matches
2. **Jaccard Similarity**: Word overlap between texts
3. **Levenshtein Distance**: Edit distance using difflib
4. **Cosine Similarity**: Vector-based similarity

### **Clustering Algorithm**
- **Greedy Approach**: Simple but effective clustering
- **Threshold-Based**: Uses configurable similarity thresholds
- **Type-Aware**: Different thresholds for different entity types

### **Canonicalization Strategy**
1. **Rule-Based**: Apply domain-specific rules first
2. **Quality-Based**: Consider confidence scores and text quality
3. **Length-Based**: Prefer longer, more descriptive forms
4. **Case-Based**: Favor properly capitalized entities

## 📝 Notes

- The system is designed to be **fast and efficient** for large datasets
- **Configurable thresholds** allow fine-tuning for different domains
- **Comprehensive statistics** provide insights into resolution quality
- **Modular design** allows easy extension and customization
