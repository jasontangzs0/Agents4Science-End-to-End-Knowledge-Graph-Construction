#!/usr/bin/env python3
"""
Configuration for Entity Resolution (ER) system.
"""

# Processing Configuration
PROCESSING_CONFIG = {
    # Input files from Information Extraction
    "entities_file": "../information_extraction/extracted_entities.json",
    "relations_file": "../information_extraction/extracted_relations.json",
    
    # Batch processing settings
    "batch_size": 1000,  # Process entities in batches
    "max_entities_per_type": 10000,  # Limit entities per type for processing
    
    # Progress reporting
    "progress_interval": 100,  # Report progress every 100 batches
}

# Entity Resolution Configuration
ENTITY_RESOLUTION_CONFIG = {
    # Similarity thresholds for different entity types
    "similarity_thresholds": {
        "FINANCIAL_INSTITUTION": 0.8,
        "FINANCIAL_INSTRUMENT": 0.9,  # Higher threshold for instruments (tickers, etc.)
        "ORGANIZATION": 0.7,
        "GOVERNMENT_AGENCY": 0.8,
        "FINANCIAL_CONCEPT": 0.6,
        "CURRENCY": 0.95,  # Very high threshold for currencies
        "PERSON": 0.8,
        "LOCATION": 0.7,
        "REGULATION": 0.8,
        "METRIC": 0.9,
        "UNKNOWN": 0.5,  # Default threshold
    },
    
    # Clustering algorithm settings
    "clustering_method": "similarity_based",  # Options: similarity_based, rule_based, hybrid
    
    # Canonicalization settings
    "canonicalization_rules": {
        "use_longest_form": True,  # Use longest form as canonical
        "prefer_proper_case": True,  # Prefer proper case over lowercase
        "remove_common_suffixes": True,  # Remove Inc., Corp., etc.
    },
    
    # Performance settings
    "max_cluster_size": 50,  # Maximum entities per cluster
    "enable_parallel_processing": True,  # Use multiprocessing
    "num_workers": 4,  # Number of parallel workers
}

# Similarity Calculation Configuration
SIMILARITY_CONFIG = {
    # String similarity methods
    "string_similarity_methods": [
        "jaccard",      # Jaccard similarity
        "levenshtein",  # Edit distance
        "cosine",       # Cosine similarity
        "exact_match",  # Exact string match
    ],
    
    # Weight for different similarity methods
    "method_weights": {
        "exact_match": 1.0,
        "jaccard": 0.3,
        "levenshtein": 0.4,
        "cosine": 0.3,
    },
    
    # Text preprocessing
    "preprocessing": {
        "lowercase": True,
        "remove_punctuation": True,
        "remove_common_words": True,
        "stem_words": False,  # Don't stem for financial terms
    },
    
    # Common words to remove
    "common_words": [
        "the", "and", "or", "of", "in", "for", "with", "by", "on", "at",
        "from", "to", "is", "are", "was", "were", "be", "been", "have",
        "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "must", "a", "an", "this", "that"
    ],
}

# Rule-based Resolution Configuration
RULE_CONFIG = {
    # Financial institution rules
    "financial_institution_rules": [
        r"(.+)\s+(Bank|Banks)$",
        r"(.+)\s+(Credit Union|Credit Unions)$",
        r"(.+)\s+(Financial|Financials)$",
        r"(.+)\s+(Investment|Investments)$",
        r"(.+)\s+(Capital|Capitals)$",
        r"(.+)\s+(Securities|Security)$",
        r"(.+)\s+(Trust|Trusts)$",
        r"(.+)\s+(Holdings|Holding)$",
    ],
    
    # Organization rules
    "organization_rules": [
        r"(.+)\s+(Inc\.?|Incorporated)$",
        r"(.+)\s+(Corp\.?|Corporation)$",
        r"(.+)\s+(LLC|L\.L\.C\.)$",
        r"(.+)\s+(Ltd\.?|Limited)$",
        r"(.+)\s+(Company|Co\.?)$",
        r"(.+)\s+(Group|Groups)$",
        r"(.+)\s+(Partners|Partnership)$",
        r"(.+)\s+(Associates|Association)$",
    ],
    
    # Government agency rules
    "government_agency_rules": [
        r"(.+)\s+(Department|Dept\.?)$",
        r"(.+)\s+(Agency|Agencies)$",
        r"(.+)\s+(Commission|Commissions)$",
        r"(.+)\s+(Board|Boards)$",
        r"(.+)\s+(Bureau|Bureaus)$",
        r"(.+)\s+(Administration|Admin)$",
        r"Federal\s+(.+)$",
    ],
    
    # Financial instrument rules
    "financial_instrument_rules": [
        r"^([A-Z]{2,5})$",  # Stock tickers
        r"(.+)\s+(Fund|Funds)$",
        r"(.+)\s+(ETF|ETFs)$",
        r"(.+)\s+(Bond|Bonds)$",
        r"(.+)\s+(Stock|Stocks)$",
        r"(.+)\s+(Share|Shares)$",
    ],
}

# Output Configuration
OUTPUT_CONFIG = {
    # Output files
    "resolved_entities_file": "resolved_entities.json",
    "entity_clusters_file": "entity_clusters.json",
    "resolution_mapping_file": "resolution_mapping.json",
    "er_results_file": "er_results.json",
    
    # Statistics file
    "statistics_file": "er_statistics.json",
    
    # Save intermediate results
    "save_intermediate": True,
    "intermediate_dir": "intermediate_results",
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    # Metrics to calculate
    "metrics": [
        "precision",
        "recall", 
        "f1_score",
        "cluster_quality",
        "canonicalization_accuracy",
    ],
    
    # Sample size for evaluation
    "evaluation_sample_size": 1000,
    
    # Manual validation sample
    "manual_validation_sample": 100,
}

def get_config():
    """Get the complete ER configuration dictionary."""
    return {
        "processing": PROCESSING_CONFIG,
        "entity_resolution": ENTITY_RESOLUTION_CONFIG,
        "similarity": SIMILARITY_CONFIG,
        "rules": RULE_CONFIG,
        "output": OUTPUT_CONFIG,
        "evaluation": EVALUATION_CONFIG,
    }

def print_config():
    """Print the current configuration."""
    config = get_config()
    print("Entity Resolution Configuration:")
    print("=" * 50)
    
    for section, settings in config.items():
        print(f"\n{section.upper()}:")
        for key, value in settings.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for subkey, subvalue in value.items():
                    print(f"    {subkey}: {subvalue}")
            else:
                print(f"  {key}: {value}")

if __name__ == "__main__":
    print_config()
