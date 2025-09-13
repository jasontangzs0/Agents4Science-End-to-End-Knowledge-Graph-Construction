#!/usr/bin/env python3
"""
LLM-as-a-Judge Configuration for CDR Dataset.
Configuration for validating CDR knowledge graph using LLM-based assessment.
"""

# LLM Configuration
LLM_CONFIG = {
    "model": "meta-llama/llama-3.3-70b-instruct",
    "temperature": 0.1,
    "max_tokens": 2000,
    "timeout": 30,
}

# Input/Output Configuration
INPUT_OUTPUT_CONFIG = {
    "knowledge_graph_file": "cdr_knowledge_graph.json",
    "ontology_file": "biomedical_ontology.json",
    "validation_results_file": "llm_judge_validation_results.json",
    "detailed_analysis_file": "llm_judge_detailed_analysis.json",
    "statistics_file": "llm_judge_statistics.json",
}

# Sampling Configuration
SAMPLING_CONFIG = {
    "total_samples": 50,  # Total number of samples to validate
    "entity_samples": 25,  # Number of entity samples
    "relation_samples": 25,  # Number of relation samples
    "graph_samples": 1,  # Number of graph-level samples
    "use_stratified_sampling": True,  # Sample across different types
    "min_confidence_threshold": 0.5,  # Minimum confidence for sampling
}

# Validation Criteria
VALIDATION_CRITERIA = {
    "entity_validation": {
        "criteria": [
            "correctness",  # Is the entity correctly identified?
            "completeness",  # Is the entity complete and well-formed?
            "relevance",  # Is the entity relevant to the biomedical domain?
            "clarity",  # Is the entity clear and unambiguous?
            "consistency"  # Is the entity consistent with the domain?
        ],
        "weights": {
            "correctness": 0.3,
            "completeness": 0.2,
            "relevance": 0.2,
            "clarity": 0.15,
            "consistency": 0.15
        }
    },
    "relation_validation": {
        "criteria": [
            "correctness",  # Is the relation correctly identified?
            "semantic_accuracy",  # Is the semantic relationship accurate?
            "contextual_relevance",  # Is the relation contextually relevant?
            "biomedical_validity",  # Is the relation valid in biomedical context?
            "consistency"  # Is the relation consistent with domain knowledge?
        ],
        "weights": {
            "correctness": 0.25,
            "semantic_accuracy": 0.25,
            "contextual_relevance": 0.2,
            "biomedical_validity": 0.2,
            "consistency": 0.1
        }
    },
    "graph_validation": {
        "criteria": [
            "coherence",  # Is the graph coherent and well-structured?
            "completeness",  # Does the graph cover the domain adequately?
            "consistency",  # Are the relationships consistent?
            "biomedical_relevance",  # Is the graph relevant to biomedical domain?
            "quality"  # Overall quality of the knowledge graph
        ],
        "weights": {
            "coherence": 0.2,
            "completeness": 0.2,
            "consistency": 0.2,
            "biomedical_relevance": 0.2,
            "quality": 0.2
        }
    }
}

# Prompts for LLM Validation
VALIDATION_PROMPTS = {
    "entity_validation": """
You are an expert in biomedical knowledge and information extraction. I need you to validate the quality of extracted biomedical entities from scientific literature.

Please evaluate the following entity extraction:

**Entity Text**: {entity_text}
**Entity Type**: {entity_type}
**Context**: {context}
**Confidence**: {confidence}

Please assess this entity on the following criteria (1-5 scale, where 1=poor, 5=excellent):

1. **Correctness**: Is the entity correctly identified and extracted?
2. **Completeness**: Is the entity complete and well-formed?
3. **Relevance**: Is the entity relevant to the biomedical domain?
4. **Clarity**: Is the entity clear and unambiguous?
5. **Consistency**: Is the entity consistent with biomedical domain knowledge?

Please provide your response in the following JSON format:

{{
  "scores": {{
    "correctness": <score>,
    "completeness": <score>,
    "relevance": <score>,
    "clarity": <score>,
    "consistency": <score>
  }},
  "overall_score": <overall_score>,
  "issues": ["list of specific issues found"],
  "recommendations": ["list of recommendations for improvement"],
  "explanation": "brief explanation of your assessment"
}}
""",

    "relation_validation": """
You are an expert in biomedical knowledge and information extraction. I need you to validate the quality of extracted biomedical relations from scientific literature.

Please evaluate the following relation extraction:

**Head Entity**: {head_entity} ({head_type})
**Tail Entity**: {tail_entity} ({tail_type})
**Relation Type**: {relation_type}
**Context**: {context}
**Confidence**: {confidence}

Please assess this relation on the following criteria (1-5 scale, where 1=poor, 5=excellent):

1. **Correctness**: Is the relation correctly identified?
2. **Semantic Accuracy**: Is the semantic relationship accurate?
3. **Contextual Relevance**: Is the relation contextually relevant?
4. **Biomedical Validity**: Is the relation valid in biomedical context?
5. **Consistency**: Is the relation consistent with domain knowledge?

Please provide your response in the following JSON format:

{{
  "scores": {{
    "correctness": <score>,
    "semantic_accuracy": <score>,
    "contextual_relevance": <score>,
    "biomedical_validity": <score>,
    "consistency": <score>
  }},
  "overall_score": <overall_score>,
  "issues": ["list of specific issues found"],
  "recommendations": ["list of recommendations for improvement"],
  "explanation": "brief explanation of your assessment"
}}
""",

    "graph_validation": """
You are an expert in biomedical knowledge and information extraction. I need you to validate the overall quality of a biomedical knowledge graph constructed from scientific literature.

Please evaluate the following knowledge graph:

**Graph Statistics**:
- Nodes: {num_nodes}
- Edges: {num_edges}
- Entity Types: {entity_types}
- Relation Types: {relation_types}

**Sample Entities**: {sample_entities}
**Sample Relations**: {sample_relations}

Please assess this knowledge graph on the following criteria (1-5 scale, where 1=poor, 5=excellent):

1. **Coherence**: Is the graph coherent and well-structured?
2. **Completeness**: Does the graph cover the biomedical domain adequately?
3. **Consistency**: Are the relationships consistent?
4. **Biomedical Relevance**: Is the graph relevant to biomedical domain?
5. **Quality**: Overall quality of the knowledge graph

Please provide your response in the following JSON format:

{{
  "scores": {{
    "coherence": <score>,
    "completeness": <score>,
    "consistency": <score>,
    "biomedical_relevance": <score>,
    "quality": <score>
  }},
  "overall_score": <overall_score>,
  "issues": ["list of specific issues found"],
  "recommendations": ["list of recommendations for improvement"],
  "explanation": "brief explanation of your assessment"
}}
"""
}

# Cost Estimation Configuration
COST_CONFIG = {
    "cost_per_1k_tokens": 0.0002,  # Estimated cost per 1K tokens
    "estimated_tokens_per_entity": 150,  # Estimated tokens per entity validation
    "estimated_tokens_per_relation": 200,  # Estimated tokens per relation validation
    "estimated_tokens_per_graph": 300,  # Estimated tokens per graph validation
}

def get_config():
    """Get the complete LLM-as-a-Judge configuration."""
    return {
        "llm": LLM_CONFIG,
        "input_output": INPUT_OUTPUT_CONFIG,
        "sampling": SAMPLING_CONFIG,
        "validation_criteria": VALIDATION_CRITERIA,
        "prompts": VALIDATION_PROMPTS,
        "cost": COST_CONFIG
    }

def estimate_cost():
    """Estimate the cost of running LLM-as-a-Judge validation."""
    config = get_config()
    sampling = config["sampling"]
    cost = config["cost"]
    
    # Calculate estimated tokens
    entity_tokens = sampling["entity_samples"] * cost["estimated_tokens_per_entity"]
    relation_tokens = sampling["relation_samples"] * cost["estimated_tokens_per_relation"]
    graph_tokens = sampling["graph_samples"] * cost["estimated_tokens_per_graph"]
    
    total_tokens = entity_tokens + relation_tokens + graph_tokens
    
    # Calculate cost
    total_cost = (total_tokens / 1000) * cost["cost_per_1k_tokens"]
    
    return {
        "total_tokens": total_tokens,
        "total_cost": total_cost,
        "breakdown": {
            "entity_validation": {
                "samples": sampling["entity_samples"],
                "tokens": entity_tokens,
                "cost": (entity_tokens / 1000) * cost["cost_per_1k_tokens"]
            },
            "relation_validation": {
                "samples": sampling["relation_samples"],
                "tokens": relation_tokens,
                "cost": (relation_tokens / 1000) * cost["cost_per_1k_tokens"]
            },
            "graph_validation": {
                "samples": sampling["graph_samples"],
                "tokens": graph_tokens,
                "cost": (graph_tokens / 1000) * cost["cost_per_1k_tokens"]
            }
        }
    }

def print_config():
    """Print the current LLM-as-a-Judge configuration."""
    config = get_config()
    print("🔧 CDR LLM-as-a-Judge Configuration")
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
    
    # Print cost estimate
    cost_estimate = estimate_cost()
    print(f"\n💰 Cost Estimate:")
    print(f"   Total Tokens: {cost_estimate['total_tokens']:,}")
    print(f"   Total Cost: ${cost_estimate['total_cost']:.4f}")
    print(f"   Breakdown:")
    for validation_type, details in cost_estimate['breakdown'].items():
        print(f"     • {validation_type}: {details['samples']} samples, {details['tokens']} tokens, ${details['cost']:.4f}")

if __name__ == "__main__":
    print_config()
