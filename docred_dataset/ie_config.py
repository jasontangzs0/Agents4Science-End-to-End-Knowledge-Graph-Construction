#!/usr/bin/env python3
"""
Configuration file for DocRED Information Extraction (IE) system.
Adapted for general knowledge extraction from document-level data.
"""

# Processing Configuration
PROCESSING_CONFIG = {
    "batch_size": 50,
    "batch_delay": 0.5,
    "max_text_length": 4000,
    "llm_threshold": 0.3,
    "progress_interval": 100,
}

# Entity Extraction Configuration
ENTITY_CONFIG = {
    "use_rule_based": True,
    "use_llm_fallback": False,  # No LLM calls for efficiency
    "confidence_threshold": 0.5,
    "max_entities_per_doc": 50,
}

# Relation Extraction Configuration
RELATION_CONFIG = {
    "use_pattern_matching": True,
    "use_llm_extraction": False,  # No LLM calls for efficiency
    "max_relations_per_doc": 30,
    "relation_confidence_threshold": 0.4,
}

# Sampling Configuration
SAMPLING_CONFIG = {
    "sample_size": None,  # Process all documents
    "sampling_strategy": "full",
    "use_stratified_sampling": False,
}

# Output Configuration
OUTPUT_CONFIG = {
    "entities_filename": "extracted_entities.json",
    "relations_filename": "extracted_relations.json",
    "ie_results_filename": "ie_results.json",
    "save_intermediate": True,
    "verbose": True,
    "save_checkpoints": True,
    "checkpoint_interval": 1000,
    "checkpoint_prefix": "ie_checkpoint_",
}

# General Knowledge Entity Patterns
RULE_PATTERNS = {
    "PERSON": [
        r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",  # Full names
        r"\b[A-Z][a-z]+ [A-Z]\. [A-Z][a-z]+\b",  # Names with middle initial
    ],
    "ORGANIZATION": [
        r"\b[A-Z][a-z]+ Inc\.?\b",
        r"\b[A-Z][a-z]+ Corp\.?\b",
        r"\b[A-Z][a-z]+ Company\b",
        r"\b[A-Z][a-z]+ University\b",
        r"\b[A-Z][a-z]+ Institute\b",
        r"\b[A-Z][a-z]+ Foundation\b",
    ],
    "LOCATION": [
        r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",  # City names
        r"\b[A-Z][a-z]+ State\b",
        r"\b[A-Z][a-z]+ Country\b",
        r"\bUnited States\b",
        r"\bUnited Kingdom\b",
    ],
    "EVENT": [
        r"\b[A-Z][a-z]+ War\b",
        r"\b[A-Z][a-z]+ Conference\b",
        r"\b[A-Z][a-z]+ Summit\b",
        r"\b[A-Z][a-z]+ Festival\b",
    ],
    "CONCEPT": [
        r"\b[A-Z][a-z]+ theory\b",
        r"\b[A-Z][a-z]+ principle\b",
        r"\b[A-Z][a-z]+ method\b",
        r"\b[A-Z][a-z]+ approach\b",
    ],
    "TIME": [
        r"\b\d{4}\b",  # Years
        r"\b[A-Z][a-z]+ \d{4}\b",  # Month Year
        r"\b\d{1,2}/\d{1,2}/\d{4}\b",  # Dates
    ],
    "MISC": [
        r"\b[A-Z]{2,5}\b",  # Acronyms
        r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",  # Multi-word entities
    ],
}

# General Knowledge Relation Patterns
RELATION_PATTERNS = {
    "located_in": [
        r"(\w+)\s+is\s+located\s+in\s+(\w+)",
        r"(\w+)\s+in\s+(\w+)",
        r"(\w+)\s+from\s+(\w+)",
    ],
    "founded_by": [
        r"(\w+)\s+was\s+founded\s+by\s+(\w+)",
        r"(\w+)\s+founded\s+(\w+)",
        r"(\w+)\s+established\s+(\w+)",
    ],
    "works_for": [
        r"(\w+)\s+works\s+for\s+(\w+)",
        r"(\w+)\s+at\s+(\w+)",
        r"(\w+)\s+employed\s+by\s+(\w+)",
    ],
    "born_in": [
        r"(\w+)\s+was\s+born\s+in\s+(\w+)",
        r"(\w+)\s+born\s+(\w+)",
    ],
    "died_in": [
        r"(\w+)\s+died\s+in\s+(\w+)",
        r"(\w+)\s+passed\s+away\s+in\s+(\w+)",
    ],
    "studied_at": [
        r"(\w+)\s+studied\s+at\s+(\w+)",
        r"(\w+)\s+graduated\s+from\s+(\w+)",
    ],
    "part_of": [
        r"(\w+)\s+is\s+part\s+of\s+(\w+)",
        r"(\w+)\s+belongs\s+to\s+(\w+)",
        r"(\w+)\s+member\s+of\s+(\w+)",
    ],
    "related_to": [
        r"(\w+)\s+related\s+to\s+(\w+)",
        r"(\w+)\s+associated\s+with\s+(\w+)",
        r"(\w+)\s+connected\s+to\s+(\w+)",
    ],
    "caused_by": [
        r"(\w+)\s+caused\s+by\s+(\w+)",
        r"(\w+)\s+due\s+to\s+(\w+)",
        r"(\w+)\s+because\s+of\s+(\w+)",
    ],
    "happened_in": [
        r"(\w+)\s+happened\s+in\s+(\w+)",
        r"(\w+)\s+occurred\s+in\s+(\w+)",
        r"(\w+)\s+took\s+place\s+in\s+(\w+)",
    ],
}

def get_config():
    """Get the complete IE configuration dictionary."""
    return {
        "processing": PROCESSING_CONFIG,
        "entity": ENTITY_CONFIG,
        "relation": RELATION_CONFIG,
        "sampling": SAMPLING_CONFIG,
        "output": OUTPUT_CONFIG,
        "rule_patterns": RULE_PATTERNS,
        "relation_patterns": RELATION_PATTERNS,
    }

def print_config():
    """Print the current IE configuration."""
    config = get_config()
    print("🔧 DocRED Information Extraction Configuration")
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
