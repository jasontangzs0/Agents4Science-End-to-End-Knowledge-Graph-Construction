"""
Configuration for LLM-as-a-Judge Knowledge Graph Validation System
Stage 5: Benchmarking Framework - LLM-as-a-Judge Validation
"""

# Input/Output Paths
INPUT_PATHS = {
    "knowledge_graph": "../knowledge_graph_assembly/knowledge_graph.json",
    "ontology": "../financial_ontology.json",
    "kg_statistics": "../knowledge_graph_assembly/kg_statistics.json",
    "kg_metadata": "../knowledge_graph_assembly/kg_metadata.json"
}

OUTPUT_PATHS = {
    "validation_results": "./llm_judge_validation_results.json",
    "detailed_analysis": "./llm_judge_detailed_analysis.json",
    "validation_statistics": "./llm_judge_statistics.json",
    "sampling_report": "./sampling_report.json",
    "quality_metrics": "./quality_metrics.json"
}

# LLM Configuration
LLM_CONFIG = {
    "model": "meta-llama/llama-3.3-70b-instruct",
    "temperature": 0.1,  # Low temperature for consistent validation
    "max_tokens": 2000,
    "timeout": 30,
    "retry_attempts": 3,
    "retry_delay": 2
}

# Sampling Strategy Configuration
SAMPLING_CONFIG = {
    "total_samples": 100,  # Total number of samples to validate
    "node_samples": 50,    # Number of nodes to validate
    "edge_samples": 50,    # Number of edges to validate
    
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
    },
    
    # Sampling methods
    "sampling_methods": ["random", "stratified", "high_confidence", "low_confidence"],
    "confidence_thresholds": {
        "high": 0.8,
        "medium": 0.5,
        "low": 0.2
    }
}

# Validation Criteria
VALIDATION_CRITERIA = {
    "node_validation": {
        "entity_type_correctness": True,
        "label_quality": True,
        "concept_type_accuracy": True,
        "confidence_reasonableness": True,
        "context_appropriateness": True
    },
    
    "edge_validation": {
        "relation_type_correctness": True,
        "subject_object_appropriateness": True,
        "relation_semantics": True,
        "confidence_reasonableness": True,
        "context_consistency": True
    },
    
    "graph_validation": {
        "connectivity_reasonableness": True,
        "entity_coherence": True,
        "relation_consistency": True,
        "overall_graph_quality": True
    }
}

# Validation Prompts
VALIDATION_PROMPTS = {
    "node_validation": """
You are an expert knowledge graph validator. Your task is to evaluate the quality of a knowledge graph node.

Node Information:
- Label: {label}
- Entity Type: {entity_type}
- Confidence: {confidence}
- Context: {context}

Please evaluate this node on the following criteria (rate 1-5, where 5 is excellent):
1. Entity Type Correctness: Is the entity type appropriate for the label?
2. Label Quality: Is the label clear, specific, and well-formed?
3. Concept Type Accuracy: Does the concept type match the entity?
4. Confidence Reasonableness: Is the confidence score appropriate?
5. Context Appropriateness: Does the context support the entity?

Provide your evaluation in JSON format:
{{
    "entity_type_correctness": <score>,
    "label_quality": <score>,
    "concept_type_accuracy": <score>,
    "confidence_reasonableness": <score>,
    "context_appropriateness": <score>,
    "overall_score": <average_score>,
    "reasoning": "<brief explanation>",
    "issues": ["<list of any issues found>"]
}}
""",
    
    "edge_validation": """
You are an expert knowledge graph validator. Your task is to evaluate the quality of a knowledge graph edge.

Edge Information:
- Subject: {subject_label} ({subject_type})
- Object: {object_label} ({object_type})
- Relation: {relation_type}
- Confidence: {confidence}
- Context: {context}

Please evaluate this edge on the following criteria (rate 1-5, where 5 is excellent):
1. Relation Type Correctness: Is the relation type appropriate for the subject-object pair?
2. Subject-Object Appropriateness: Do the subject and object make sense for this relation?
3. Relation Semantics: Does the relation semantically make sense?
4. Confidence Reasonableness: Is the confidence score appropriate?
5. Context Consistency: Does the context support this relation?

Provide your evaluation in JSON format:
{{
    "relation_type_correctness": <score>,
    "subject_object_appropriateness": <score>,
    "relation_semantics": <score>,
    "confidence_reasonableness": <score>,
    "context_consistency": <score>,
    "overall_score": <average_score>,
    "reasoning": "<brief explanation>",
    "issues": ["<list of any issues found>"]
}}
""",
    
    "graph_validation": """
You are an expert knowledge graph validator. Your task is to evaluate the overall quality of a knowledge graph.

Graph Information:
- Total Nodes: {total_nodes}
- Total Edges: {total_edges}
- Graph Density: {density}
- Connected Components: {components}
- Entity Type Distribution: {entity_distribution}
- Relation Type Distribution: {relation_distribution}

Please evaluate this graph on the following criteria (rate 1-5, where 5 is excellent):
1. Connectivity Reasonableness: Is the graph connectivity appropriate?
2. Entity Coherence: Are the entities coherent and well-distributed?
3. Relation Consistency: Are the relations consistent and meaningful?
4. Overall Graph Quality: How would you rate the overall quality?

Provide your evaluation in JSON format:
{{
    "connectivity_reasonableness": <score>,
    "entity_coherence": <score>,
    "relation_consistency": <score>,
    "overall_graph_quality": <score>,
    "overall_score": <average_score>,
    "reasoning": "<brief explanation>",
    "strengths": ["<list of strengths>"],
    "weaknesses": ["<list of weaknesses>"],
    "recommendations": ["<list of improvement recommendations>"]
}}
"""
}

# Quality Metrics Configuration
QUALITY_METRICS = {
    "scoring_weights": {
        "node_quality": 0.4,
        "edge_quality": 0.4,
        "graph_quality": 0.2
    },
    
    "thresholds": {
        "excellent": 4.5,
        "good": 3.5,
        "fair": 2.5,
        "poor": 1.5
    },
    
    "aggregation_methods": ["mean", "median", "weighted_mean"]
}

# Processing Configuration
PROCESSING_CONFIG = {
    "batch_size": 10,
    "max_concurrent_requests": 5,
    "progress_reporting_interval": 10,
    "save_intermediate_results": True,
    "intermediate_save_interval": 20
}

# Error Handling
ERROR_HANDLING = {
    "max_retries": 3,
    "retry_delay": 2,
    "skip_failed_validations": True,
    "log_errors": True,
    "error_threshold": 0.1  # Skip if more than 10% of validations fail
}
