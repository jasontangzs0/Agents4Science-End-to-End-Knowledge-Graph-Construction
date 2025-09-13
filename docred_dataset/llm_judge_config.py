#!/usr/bin/env python3
"""
Configuration for DocRED LLM-as-a-Judge Knowledge Graph Validation System
Adapted for general knowledge validation from document-level relation extraction.
"""

# Input/Output Paths
INPUT_PATHS = {
    "knowledge_graph": "./ie_results.json",
    "ontology": "./general_ontology.json",
    "entities": "./extracted_entities.json",
    "relations": "./extracted_relations.json"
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

# Sampling Strategy Configuration for DocRED
SAMPLING_CONFIG = {
    "total_samples": 50,  # Reduced for DocRED (smaller dataset)
    "entity_samples": 25,    # Number of entities to validate
    "relation_samples": 25,  # Number of relations to validate
    
    # Stratified sampling by entity type (based on DocRED results)
    "entity_type_sampling": {
        "PERSON": 15,
        "ORGANIZATION": 5,
        "LOCATION": 2,
        "EVENT": 1,
        "CONCEPT": 1,
        "TIME": 1
    },
    
    # Stratified sampling by relation type (based on DocRED results)
    "relation_type_sampling": {
        "located_in": 10,
        "works_for": 5,
        "founded_by": 3,
        "part_of": 2,
        "born_in": 2,
        "related_to": 2,
        "caused_by": 1
    },
    
    # Sampling methods
    "sampling_methods": ["random", "stratified", "high_confidence", "low_confidence"],
    "confidence_thresholds": {
        "high": 0.8,
        "medium": 0.5,
        "low": 0.2
    }
}

# Validation Criteria for General Knowledge
VALIDATION_CRITERIA = {
    "entity_validation": {
        "accuracy": "Is the entity correctly identified and classified?",
        "relevance": "Is the entity relevant to the document content?",
        "completeness": "Is the entity extraction complete and not fragmented?",
        "consistency": "Is the entity type classification consistent with the content?",
        "uniqueness": "Is the entity distinct and not a duplicate?"
    },
    "relation_validation": {
        "accuracy": "Is the relation correctly identified between the entities?",
        "relevance": "Is the relation meaningful and contextually appropriate?",
        "completeness": "Are both head and tail entities correctly identified?",
        "consistency": "Is the relation type consistent with the semantic relationship?",
        "evidence": "Is there sufficient textual evidence for the relation?"
    },
    "graph_validation": {
        "coherence": "Does the overall graph structure make sense?",
        "completeness": "Are important entities and relations captured?",
        "consistency": "Are there conflicting or contradictory relations?",
        "coverage": "Does the graph cover the main topics in the documents?"
    }
}

# Quality Metrics
QUALITY_METRICS = {
    "entity_quality": {
        "precision": "Proportion of correctly identified entities",
        "recall": "Proportion of actual entities that were identified",
        "f1_score": "Harmonic mean of precision and recall",
        "accuracy": "Overall correctness of entity identification"
    },
    "relation_quality": {
        "precision": "Proportion of correctly identified relations",
        "recall": "Proportion of actual relations that were identified", 
        "f1_score": "Harmonic mean of precision and recall",
        "accuracy": "Overall correctness of relation identification"
    },
    "graph_quality": {
        "coherence_score": "Overall logical consistency of the graph",
        "completeness_score": "Coverage of important information",
        "consistency_score": "Absence of contradictory information"
    }
}

# Scoring System
SCORING_SYSTEM = {
    "scale": "1-5",  # 1 = Poor, 2 = Below Average, 3 = Average, 4 = Good, 5 = Excellent
    "criteria_weights": {
        "accuracy": 0.3,
        "relevance": 0.2,
        "completeness": 0.2,
        "consistency": 0.2,
        "uniqueness": 0.1
    },
    "overall_thresholds": {
        "excellent": 4.5,
        "good": 3.5,
        "average": 2.5,
        "below_average": 1.5,
        "poor": 1.0
    }
}

# Validation Prompts
VALIDATION_PROMPTS = {
    "entity_validation": """
You are an expert in knowledge extraction and general knowledge validation. Please evaluate the quality of the following entity extraction from a document.

Document Title: {document_title}
Document Context: {document_context}
Extracted Entity: {entity_text}
Entity Type: {entity_type}
Confidence: {confidence}

Please evaluate this entity extraction on the following criteria (1-5 scale):
1. Accuracy: Is the entity correctly identified and classified?
2. Relevance: Is the entity relevant to the document content?
3. Completeness: Is the entity extraction complete and not fragmented?
4. Consistency: Is the entity type classification consistent with the content?
5. Uniqueness: Is the entity distinct and not a duplicate?

Provide your response in JSON format:
{{
    "accuracy": <score>,
    "relevance": <score>,
    "completeness": <score>,
    "consistency": <score>,
    "uniqueness": <score>,
    "overall_score": <average_score>,
    "reasoning": "<explanation>",
    "issues": ["<issue1>", "<issue2>"],
    "recommendations": ["<recommendation1>", "<recommendation2>"]
}}
""",
    
    "relation_validation": """
You are an expert in knowledge extraction and general knowledge validation. Please evaluate the quality of the following relation extraction from a document.

Document Title: {document_title}
Document Context: {document_context}
Head Entity: {head_entity} ({head_type})
Tail Entity: {tail_entity} ({tail_type})
Relation: {relation}
Evidence: {evidence}
Confidence: {confidence}

Please evaluate this relation extraction on the following criteria (1-5 scale):
1. Accuracy: Is the relation correctly identified between the entities?
2. Relevance: Is the relation meaningful and contextually appropriate?
3. Completeness: Are both head and tail entities correctly identified?
4. Consistency: Is the relation type consistent with the semantic relationship?
5. Evidence: Is there sufficient textual evidence for the relation?

Provide your response in JSON format:
{{
    "accuracy": <score>,
    "relevance": <score>,
    "completeness": <score>,
    "consistency": <score>,
    "evidence": <score>,
    "overall_score": <average_score>,
    "reasoning": "<explanation>",
    "issues": ["<issue1>", "<issue2>"],
    "recommendations": ["<recommendation1>", "<recommendation2>"]
}}
""",
    
    "graph_validation": """
You are an expert in knowledge graph construction and validation. Please evaluate the overall quality of the following knowledge graph constructed from document-level relation extraction.

Graph Statistics:
- Total Entities: {total_entities}
- Total Relations: {total_relations}
- Entity Types: {entity_types}
- Relation Types: {relation_types}

Sample Entities: {sample_entities}
Sample Relations: {sample_relations}

Please evaluate the overall graph quality on the following criteria (1-5 scale):
1. Coherence: Does the overall graph structure make sense?
2. Completeness: Are important entities and relations captured?
3. Consistency: Are there conflicting or contradictory relations?
4. Coverage: Does the graph cover the main topics in the documents?

Provide your response in JSON format:
{{
    "coherence": <score>,
    "completeness": <score>,
    "consistency": <score>,
    "coverage": <score>,
    "overall_score": <average_score>,
    "reasoning": "<explanation>",
    "strengths": ["<strength1>", "<strength2>"],
    "weaknesses": ["<weakness1>", "<weakness2>"],
    "recommendations": ["<recommendation1>", "<recommendation2>"]
}}
"""
}

def get_config():
    """Get the complete LLM-as-a-Judge configuration dictionary."""
    return {
        "input_paths": INPUT_PATHS,
        "output_paths": OUTPUT_PATHS,
        "llm_config": LLM_CONFIG,
        "sampling_config": SAMPLING_CONFIG,
        "validation_criteria": VALIDATION_CRITERIA,
        "quality_metrics": QUALITY_METRICS,
        "scoring_system": SCORING_SYSTEM,
        "validation_prompts": VALIDATION_PROMPTS
    }

def print_config():
    """Print the current LLM-as-a-Judge configuration."""
    config = get_config()
    print("🔧 DocRED LLM-as-a-Judge Configuration")
    print("=" * 50)
    
    for section, settings in config.items():
        print(f"\n📋 {section.upper()}:")
        if isinstance(settings, dict):
            for key, value in settings.items():
                print(f"   {key}: {value}")
        elif isinstance(settings, list):
            for item in settings:
                print(f"   - {item}")
    
    print("\n" + "=" * 50)
