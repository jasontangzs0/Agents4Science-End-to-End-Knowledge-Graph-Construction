# Knowledge Graph Assembly (KGA) - Stage 4

## Overview

The Knowledge Graph Assembly system builds the final knowledge graph from resolved entities and relations. This stage integrates all previous pipeline outputs into a comprehensive, queryable knowledge graph.

## 🎯 What It Does

The system performs **comprehensive knowledge graph assembly** by:

1. **Graph Construction**: Builds the final knowledge graph structure
2. **Node Creation**: Creates nodes from resolved entity clusters
3. **Edge Creation**: Creates edges from extracted relations
4. **Quality Assessment**: Evaluates graph quality and connectivity
5. **Multi-Format Export**: Exports in JSON, GraphML, and GEXF formats

## 🚀 Quick Start

### Run Knowledge Graph Assembly

```bash
# Navigate to KGA directory
cd knowledge_graph_assembly

# Run knowledge graph assembly on full dataset
python run_kga.py
```

### Check Configuration

```bash
# View current configuration
python -c "from kga_config import print_config; print_config()"
```

## 📋 System Components

### 1. **Graph Builder** (`graph_builder.py`)
- Main knowledge graph assembly engine
- Creates nodes from resolved entities
- Creates edges from extracted relations
- Calculates comprehensive statistics
- Exports in multiple formats

### 2. **Configuration** (`kga_config.py`)
- Centralized configuration management
- Graph structure settings
- Storage format options
- Quality control parameters

### 3. **Pipeline Runner** (`run_kga.py`)
- Orchestrates the full KGA process
- Provides progress monitoring
- Generates comprehensive reports

## 🔧 Configuration Options

### Graph Structure Settings
- **Node Properties**: Include entity properties, confidence scores, document references
- **Edge Properties**: Include relation properties, confidence scores, extraction methods
- **Quality Filtering**: Minimum confidence thresholds for entities and relations

### Storage Formats
- **JSON**: Human-readable format for analysis
- **GraphML**: Standard format for Gephi and other tools
- **GEXF**: Gephi Exchange Format
- **Neo4j**: Professional graph database (optional)

### Quality Control
- **Confidence Thresholds**: Filter low-confidence entities and relations
- **Common Phrase Filtering**: Exclude very common phrases
- **Consistency Checks**: Validate entity-relation consistency

## 📊 Input Data

The system integrates data from all previous stages:

### From Stage 1: Ontology Induction
- **Concept Types**: 42 financial concept types
- **Relation Types**: 120 relation types
- **Ontology Structure**: Hierarchical concept relationships

### From Stage 2: Information Extraction
- **Entities**: 22,780 extracted entities
- **Relations**: 10,276 extracted relations
- **Document Coverage**: 5,500 documents processed

### From Stage 3: Entity Resolution
- **Resolved Entities**: 475 entity clusters
- **Resolution Mapping**: Canonical form mappings
- **Quality Metrics**: 95.9% resolution rate

## 📈 Output Files

The system generates multiple output formats:

### 1. **knowledge_graph.json**
Complete graph in JSON format with:
- Node and edge data
- Properties and metadata
- Statistics and quality metrics

### 2. **knowledge_graph.graphml**
GraphML format for Gephi and other tools:
- Standard graph format
- Node and edge attributes
- Directed graph structure

### 3. **knowledge_graph.gexf**
GEXF format for Gephi:
- Gephi Exchange Format
- Rich attribute support
- Visualization-ready

### 4. **kg_statistics.json**
Comprehensive statistics including:
- Basic graph metrics
- Connectivity analysis
- Degree distributions
- Entity/relation type distributions

### 5. **kg_metadata.json**
Graph metadata including:
- Creation timestamp
- Processing information
- Quality scores
- Configuration details

## 🎯 Key Features

### **Comprehensive Integration**
- **Multi-Stage Integration**: Combines all pipeline outputs
- **Quality Preservation**: Maintains confidence scores and metadata
- **Document Traceability**: Links entities/relations to source documents

### **Advanced Graph Analysis**
- **Connectivity Metrics**: Connected components, density, clustering
- **Degree Analysis**: In-degree, out-degree, degree distributions
- **Quality Scoring**: Overall graph quality assessment

### **Multi-Format Export**
- **JSON**: For analysis and processing
- **GraphML**: For Gephi visualization
- **GEXF**: For Gephi and other tools
- **Neo4j**: For professional graph databases

### **Quality Control**
- **Confidence Filtering**: Remove low-confidence entities/relations
- **Consistency Validation**: Ensure entity-relation consistency
- **Common Phrase Filtering**: Remove overly common phrases

## 📈 Expected Results

Based on the previous stages:
- **Input Nodes**: ~475 resolved entity clusters
- **Input Edges**: ~10,276 relations
- **Expected Graph Size**: Medium-sized, well-connected graph
- **Quality Score**: High quality with good connectivity
- **Processing Time**: ~5-15 seconds

## 🔍 Example Output

```
📋 Knowledge Graph Assembly Results
==================================================
📊 Basic Statistics:
   - Total Nodes: 475
   - Total Edges: 8,234
   - Graph Density: 0.036
   - Quality Score: 0.847
   - Processing Time: 12.3s

🔗 Connectivity:
   - Connected Components: 23
   - Largest Component: 398 nodes
   - Is Connected: False

📈 Degree Statistics:
   - Average In-Degree: 17.3
   - Average Out-Degree: 17.3
   - Max In-Degree: 156
   - Max Out-Degree: 142

🏷️  Entity Type Distribution:
   FINANCIAL_INSTITUTION: 125 nodes
   FINANCIAL_INSTRUMENT: 98 nodes
   GOVERNMENT_AGENCY: 87 nodes
   FINANCIAL_CONCEPT: 76 nodes
   ORGANIZATION: 45 nodes

🔗 Relation Type Distribution:
   pays: 2,234 edges
   owns: 1,876 edges
   trades: 1,234 edges
   receives: 987 edges
   invests_in: 756 edges
```

## 🚀 Next Steps

After Knowledge Graph Assembly, the system is ready for:
- **Stage 5**: Benchmarking Framework
- **Stage 6**: Evaluation via Question Answering
- **Graph Analysis**: Using Gephi or other tools
- **Query Processing**: Using Neo4j or custom queries

## 🛠️ Technical Details

### **Graph Construction**
The system builds a directed graph where:
- **Nodes**: Represent resolved entities with properties
- **Edges**: Represent relations with confidence scores
- **Properties**: Include metadata, confidence, document references

### **Quality Assessment**
- **Connectivity Score**: Based on edge-to-node ratio
- **Coverage Score**: Based on entity type diversity
- **Confidence Score**: Based on average confidence
- **Overall Quality**: Weighted combination of all scores

### **Export Formats**
- **JSON**: Custom format for analysis
- **GraphML**: XML-based standard format
- **GEXF**: Gephi-specific format
- **Neo4j**: Cypher queries for database import

## 📝 Notes

- The system is designed to be **fast and efficient** for large datasets
- **Multiple export formats** ensure compatibility with various tools
- **Quality metrics** provide insights into graph structure and quality
- **Modular design** allows easy extension and customization
- **Zero LLM usage** - completely rule-based and cost-free
