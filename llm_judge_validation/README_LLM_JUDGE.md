# LLM-as-a-Judge Knowledge Graph Validation System

## Overview

The LLM-as-a-Judge validation system is **Stage 5** of the end-to-end knowledge graph construction and evaluation pipeline. This system uses Large Language Models (LLMs) to validate the quality of the constructed knowledge graph, providing objective assessments of nodes, edges, and overall graph structure.

## 🎯 Purpose

- **Quality Assessment**: Evaluate the quality of extracted entities, relations, and overall graph structure
- **Objective Validation**: Use LLMs as objective judges to assess knowledge graph quality
- **Comprehensive Coverage**: Validate across all entity types, relation types, and graph components
- **Actionable Insights**: Provide detailed feedback and recommendations for improvement

## 🏗️ System Architecture

### Core Components

1. **LLMJudgeValidator**: Main validation class that orchestrates the validation process
2. **ValidationResult**: Data structure for individual validation results
3. **GraphValidationResult**: Data structure for graph-level validation results
4. **Sampling Strategy**: Intelligent sampling to ensure comprehensive coverage
5. **Quality Metrics**: Comprehensive quality assessment framework

### Key Features

- **Stratified Sampling**: Ensures coverage across all entity types and relation types
- **Multi-level Validation**: Node-level, edge-level, and graph-level validation
- **Comprehensive Scoring**: 5-point scale evaluation across multiple criteria
- **Detailed Analysis**: Provides reasoning, issues, and recommendations
- **Batch Processing**: Efficient processing of large knowledge graphs
- **Error Handling**: Robust error handling and retry mechanisms

## 📁 File Structure

```
llm_judge_validation/
├── llm_judge_config.py          # Configuration and parameters
├── llm_judge_validator.py       # Main validation system
├── run_llm_judge_validation.py  # Pipeline script
├── test_llm_judge.py           # Test script
└── README_LLM_JUDGE.md         # This documentation
```

## 🚀 How to Run

### Prerequisites

1. **Virtual Environment**: Ensure you're in the activated virtual environment
2. **Input Files**: Knowledge graph and ontology files from previous stages
3. **OpenRouter API**: Valid API key for LLM access

### Basic Usage

```bash
# Navigate to the LLM-as-a-Judge directory
cd llm_judge_validation

# Activate virtual environment
source ../venv/bin/activate

# Run the validation pipeline
python run_llm_judge_validation.py
```

### Test the System

```bash
# Run tests to verify functionality
python test_llm_judge.py
```

## ⚙️ Configuration

### Sampling Configuration

The system uses intelligent sampling to ensure comprehensive validation:

```python
SAMPLING_CONFIG = {
    "total_samples": 100,        # Total samples to validate
    "node_samples": 50,          # Number of nodes to validate
    "edge_samples": 50,          # Number of edges to validate
    
    # Stratified sampling by entity type
    "entity_type_sampling": {
        "GOVERNMENT_AGENCY": 15,
        "REGULATION": 10,
        "ORGANIZATION": 10,
        "FINANCIAL_INSTITUTION": 8,
        "FINANCIAL_INSTRUMENT": 4,
        "FINANCIAL_CONCEPT": 2,
        "LOCATION": 1
    },
    
    # Stratified sampling by relation type
    "relation_type_sampling": {
        "owns": 15,
        "pays": 15,
        "compares": 8,
        "depends_on": 5,
        "includes": 3,
        "affects": 2,
        "calculates": 1,
        "requires": 1
    }
}
```

### Validation Criteria

The system evaluates multiple criteria for each component:

#### Node Validation
- **Entity Type Correctness**: Is the entity type appropriate?
- **Label Quality**: Is the label clear and well-formed?
- **Concept Type Accuracy**: Does the concept type match?
- **Confidence Reasonableness**: Is the confidence score appropriate?
- **Context Appropriateness**: Does the context support the entity?

#### Edge Validation
- **Relation Type Correctness**: Is the relation type appropriate?
- **Subject-Object Appropriateness**: Do the entities make sense for this relation?
- **Relation Semantics**: Does the relation semantically make sense?
- **Confidence Reasonableness**: Is the confidence score appropriate?
- **Context Consistency**: Does the context support this relation?

#### Graph Validation
- **Connectivity Reasonableness**: Is the graph connectivity appropriate?
- **Entity Coherence**: Are the entities coherent and well-distributed?
- **Relation Consistency**: Are the relations consistent and meaningful?
- **Overall Graph Quality**: How would you rate the overall quality?

## 📊 Output and Results

### Generated Files

1. **llm_judge_validation_results.json**: Complete validation results
2. **llm_judge_detailed_analysis.json**: Detailed analysis and insights
3. **llm_judge_statistics.json**: Validation statistics and metrics
4. **sampling_report.json**: Sampling strategy and coverage report
5. **quality_metrics.json**: Quality assessment and recommendations

### Result Structure

```json
{
  "validation_summary": {
    "total_validations": 100,
    "successful_validations": 95,
    "failed_validations": 5,
    "validation_time": 45.2,
    "average_scores": {
      "nodes": 4.2,
      "edges": 3.8,
      "graph": 4.0
    }
  },
  "node_validation": {
    "total_nodes_validated": 50,
    "average_node_score": 4.2,
    "node_results": [...]
  },
  "edge_validation": {
    "total_edges_validated": 50,
    "average_edge_score": 3.8,
    "edge_results": [...]
  },
  "graph_validation": {
    "overall_score": 4.0,
    "scores": {...},
    "reasoning": "...",
    "strengths": [...],
    "weaknesses": [...],
    "recommendations": [...]
  }
}
```

## 🎯 Quality Metrics

### Scoring System

- **5-Point Scale**: 1 (Poor) to 5 (Excellent)
- **Weighted Average**: Node quality (40%), Edge quality (40%), Graph quality (20%)
- **Quality Levels**: Excellent (≥4.5), Good (≥3.5), Fair (≥2.5), Poor (<2.5)

### Key Metrics

- **Overall Quality Score**: Weighted average of all components
- **Success Rate**: Percentage of successful validations
- **Validation Rate**: Validations per second
- **Issue Analysis**: Common problems and patterns
- **Recommendation Quality**: Actionable improvement suggestions

## 🔧 Technical Details

### LLM Integration

- **Model**: Llama 3.3 70B via OpenRouter API
- **Temperature**: 0.1 (low for consistent validation)
- **Max Tokens**: 2000 per validation
- **Timeout**: 30 seconds per request
- **Retry Logic**: 3 attempts with 2-second delay

### Performance Optimization

- **Batch Processing**: Process multiple validations efficiently
- **Rate Limiting**: 0.5-second delay between requests
- **Error Handling**: Skip failed validations and continue
- **Progress Reporting**: Real-time progress updates
- **Intermediate Saves**: Save results periodically

### Memory Management

- **Efficient Sampling**: Only load and process sampled items
- **Streaming Results**: Process and save results incrementally
- **Cleanup**: Automatic cleanup of temporary files

## 📈 Expected Results

### Typical Performance

- **Validation Time**: 30-60 seconds for 100 samples
- **Success Rate**: 90-95% successful validations
- **Quality Scores**: 3.5-4.5 average scores
- **Coverage**: 100% of entity types and relation types

### Quality Benchmarks

- **Excellent**: Overall score ≥ 4.5
- **Good**: Overall score ≥ 3.5
- **Fair**: Overall score ≥ 2.5
- **Poor**: Overall score < 2.5

## 🚨 Error Handling

### Common Issues

1. **API Rate Limiting**: Automatic retry with delays
2. **Network Timeouts**: Retry with exponential backoff
3. **Invalid Responses**: Skip and continue with next validation
4. **File I/O Errors**: Graceful error handling and logging

### Troubleshooting

- **Check API Key**: Ensure OpenRouter API key is valid
- **Verify Input Files**: Ensure knowledge graph and ontology files exist
- **Monitor Rate Limits**: Adjust delays if hitting rate limits
- **Check Logs**: Review error messages for specific issues

## 🔄 Integration with Pipeline

### Input Dependencies

- **Knowledge Graph**: From Stage 4 (Knowledge Graph Assembly)
- **Ontology**: From Stage 1 (Ontology Induction)
- **Statistics**: From previous stages for context

### Output Usage

- **Quality Assessment**: For pipeline evaluation
- **Improvement Guidance**: For system refinement
- **Benchmarking**: For comparison with other systems
- **Documentation**: For research and publication

## 📚 Research Applications

### Benchmarking

- **Quality Comparison**: Compare different KG construction methods
- **Performance Evaluation**: Assess system performance across domains
- **Improvement Tracking**: Monitor quality improvements over time

### Publication

- **Dataset Quality**: Validate benchmark dataset quality
- **Method Evaluation**: Compare different validation approaches
- **Reproducibility**: Ensure consistent evaluation standards

## 🎉 Success Criteria

The LLM-as-a-Judge validation system is considered successful when:

- ✅ **High Success Rate**: >90% successful validations
- ✅ **Comprehensive Coverage**: All entity types and relation types validated
- ✅ **Quality Insights**: Actionable recommendations provided
- ✅ **Efficient Processing**: <60 seconds for 100 samples
- ✅ **Reliable Results**: Consistent and reproducible validation

## 🔮 Future Enhancements

### Planned Features

1. **Multi-Model Validation**: Support for multiple LLM models
2. **Human-in-the-Loop**: Integration with human validation
3. **Adaptive Sampling**: Dynamic sampling based on quality patterns
4. **Real-time Validation**: Live validation during KG construction
5. **Comparative Analysis**: Compare validation across different systems

### Research Directions

- **Validation Accuracy**: Improve LLM validation accuracy
- **Cost Optimization**: Reduce validation costs while maintaining quality
- **Domain Adaptation**: Adapt validation criteria for different domains
- **Automated Improvement**: Use validation feedback for automatic system improvement

---

**Stage 5: LLM-as-a-Judge Validation** provides comprehensive, objective quality assessment of the constructed knowledge graph, enabling data-driven improvements and ensuring high-quality results for the end-to-end pipeline.
