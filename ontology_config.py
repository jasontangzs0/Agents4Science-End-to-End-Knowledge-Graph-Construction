#!/usr/bin/env python3
"""
Configuration file for ontology induction system.
Allows easy customization of sampling strategies and processing parameters.
"""

# Sampling Configuration
SAMPLING_CONFIG = {
    # Number of documents to sample from the full dataset
    "sample_size": 15,
    
    # Sampling strategy: "random", "diverse", or "representative"
    "sampling_strategy": "diverse",
    
    # For diverse sampling: bucket size for grouping documents by length
    "diversity_bucket_size": 500,
}

# Processing Configuration
PROCESSING_CONFIG = {
    # Number of documents to process in each batch
    "batch_size": 3,
    
    # Delay between batches (seconds) to avoid rate limiting
    "batch_delay": 2,
    
    # Maximum text length per batch to avoid token limits
    "max_text_length": 3000,
}

# LLM Configuration
LLM_CONFIG = {
    # Model to use (should match OpenRouter model identifier)
    "model": "meta-llama/llama-3.3-70b-instruct",
    
    # Temperature for concept extraction
    "concept_temperature": 0.3,
    
    # Temperature for relation extraction
    "relation_temperature": 0.3,
    
    # Temperature for entity categorization
    "categorization_temperature": 0.2,
}

# Entity Type Categories
ENTITY_TYPES = [
    "ORGANIZATION",      # Companies, institutions, agencies
    "FINANCIAL_INSTRUMENT",  # Stocks, bonds, funds, derivatives
    "FINANCIAL_CONCEPT",     # Abstract ideas (interest rates, dividends, taxes)
    "CURRENCY",          # Currencies and monetary units
    "PERSON",            # Individuals, CEOs, economists
    "LOCATION",          # Places, markets, countries
    "REGULATION",        # Laws, rules, policies
    "METRIC",            # Measurements and indicators
]

# Financial Relationship Types
RELATIONSHIP_TYPES = [
    # Ownership and control
    "owns", "invests_in", "manages", "controls",
    
    # Regulatory
    "regulates", "governs", "oversees", "supervises",
    
    # Influence and impact
    "affects", "influences", "impacts", "determines",
    
    # Financial transactions
    "pays", "receives", "distributes", "collects",
    
    # Trading and exchange
    "trades", "exchanges", "converts", "sells",
    
    # Calculation and measurement
    "calculates", "measures", "determines", "computes",
]

# Output Configuration
OUTPUT_CONFIG = {
    # Output filename for the ontology
    "ontology_filename": "financial_ontology.json",
    
    # Whether to save intermediate results
    "save_intermediate": False,
    
    # Whether to print detailed progress
    "verbose": True,
}

def get_config():
    """Get the complete configuration dictionary."""
    return {
        "sampling": SAMPLING_CONFIG,
        "processing": PROCESSING_CONFIG,
        "llm": LLM_CONFIG,
        "entity_types": ENTITY_TYPES,
        "relationship_types": RELATIONSHIP_TYPES,
        "output": OUTPUT_CONFIG,
    }

def print_config():
    """Print the current configuration."""
    config = get_config()
    print("🔧 Ontology Induction Configuration")
    print("=" * 40)
    
    for section, settings in config.items():
        print(f"\n📋 {section.upper()}:")
        if isinstance(settings, dict):
            for key, value in settings.items():
                print(f"   {key}: {value}")
        elif isinstance(settings, list):
            for item in settings:
                print(f"   - {item}")
    
    print("\n" + "=" * 40)
