#!/usr/bin/env python3
"""
Configuration file for Information Extraction (IE) system.
Stage 2 of the knowledge graph construction pipeline.
"""

# Processing Configuration
PROCESSING_CONFIG = {
    # Number of documents to process in each batch (larger for full dataset)
    "batch_size": 50,  # Increased for efficiency with full dataset
    
    # Delay between batches (seconds) to avoid rate limiting
    "batch_delay": 0.5,  # Reduced delay for faster processing
    
    # Maximum text length per batch to avoid token limits
    "max_text_length": 4000,
    
    # Use LLM only for complex extraction cases
    "llm_threshold": 0.3,  # Use LLM if confidence < 30%
    
    # Progress reporting interval
    "progress_interval": 100,  # Report progress every 100 documents
}

# Entity Extraction Configuration
ENTITY_CONFIG = {
    # Use rule-based extraction for high-confidence cases
    "use_rule_based": True,
    
    # Use LLM only for ambiguous cases (DISABLED for full dataset)
    "use_llm_fallback": False,  # No LLM calls for full dataset
    
    # Minimum confidence threshold for rule-based extraction
    "confidence_threshold": 0.5,  # Lowered since no LLM fallback
    
    # Maximum number of entities to extract per document
    "max_entities_per_doc": 50,
}

# Relation Extraction Configuration
RELATION_CONFIG = {
    # Use pattern matching for common relation types
    "use_pattern_matching": True,
    
    # Use LLM for complex relation extraction (DISABLED for full dataset)
    "use_llm_extraction": False,  # No LLM calls for full dataset
    
    # Maximum number of relations to extract per document
    "max_relations_per_doc": 30,
    
    # Minimum confidence for relation extraction
    "relation_confidence_threshold": 0.4,  # Balanced for quality and coverage
}

# Sampling Configuration for IE
SAMPLING_CONFIG = {
    # Number of documents to process for IE (None = all documents)
    "sample_size": None,  # Set to None for full dataset
    
    # Sampling strategy: "random", "diverse", "representative", "full"
    "sampling_strategy": "full",  # "full" for entire dataset
    
    # Use stratified sampling to ensure coverage
    "use_stratified_sampling": False,  # Not needed for full dataset
}

# Output Configuration
OUTPUT_CONFIG = {
    # Output filename for extracted entities
    "entities_filename": "extracted_entities.json",
    
    # Output filename for extracted relations
    "relations_filename": "extracted_relations.json",
    
    # Output filename for combined IE results
    "ie_results_filename": "ie_results.json",
    
    # Whether to save intermediate results
    "save_intermediate": True,
    
    # Whether to print detailed progress
    "verbose": True,
    
    # Checkpointing for large datasets
    "save_checkpoints": True,
    "checkpoint_interval": 1000,  # Save checkpoint every 1000 documents
    "checkpoint_prefix": "ie_checkpoint_",
}

# Rule-based Extraction Patterns (Enhanced for no-LLM extraction)
RULE_PATTERNS = {
    # Financial institution patterns
    "FINANCIAL_INSTITUTION": [
        r"\b[A-Z][a-z]+ Bank\b",
        r"\b[A-Z][a-z]+ Credit Union\b",
        r"\b[A-Z][a-z]+ Financial\b",
        r"\b[A-Z][a-z]+ Investment\b",
        r"\b[A-Z][a-z]+ Capital\b",
        r"\b[A-Z][a-z]+ Securities\b",
        r"\b[A-Z][a-z]+ Trust\b",
        r"\b[A-Z][a-z]+ Holdings\b",
    ],
    
    # Financial instrument patterns
    "FINANCIAL_INSTRUMENT": [
        r"\b[A-Z]{2,5}\b",  # Stock tickers
        r"\b\d+\.\d+% bonds?\b",
        r"\b[A-Z][a-z]+ Fund\b",
        r"\b[A-Z][a-z]+ ETF\b",
        r"\b[A-Z][a-z]+ Mutual Fund\b",
        r"\b[A-Z][a-z]+ Index Fund\b",
        r"\b[A-Z][a-z]+ Bond Fund\b",
        r"\b[A-Z][a-z]+ Money Market\b",
        r"\bTreasury [A-Z][a-z]+\b",
        r"\bMunicipal [A-Z][a-z]+\b",
    ],
    
    # Organization patterns
    "ORGANIZATION": [
        r"\b[A-Z][a-z]+ Inc\.?\b",
        r"\b[A-Z][a-z]+ Corp\.?\b",
        r"\b[A-Z][a-z]+ LLC\b",
        r"\b[A-Z][a-z]+ Ltd\.?\b",
        r"\b[A-Z][a-z]+ Company\b",
        r"\b[A-Z][a-z]+ Group\b",
        r"\b[A-Z][a-z]+ Partners\b",
        r"\b[A-Z][a-z]+ Associates\b",
    ],
    
    # Government agency patterns
    "GOVERNMENT_AGENCY": [
        r"\b[A-Z]{2,4}\b",  # Acronyms like IRS, SEC, FDA
        r"\b[A-Z][a-z]+ Department\b",
        r"\b[A-Z][a-z]+ Agency\b",
        r"\bFederal [A-Z][a-z]+\b",
        r"\b[A-Z][a-z]+ Commission\b",
        r"\b[A-Z][a-z]+ Board\b",
        r"\b[A-Z][a-z]+ Bureau\b",
        r"\b[A-Z][a-z]+ Administration\b",
    ],
    
    # Financial concept patterns
    "FINANCIAL_CONCEPT": [
        r"\binterest rate[s]?\b",
        r"\bdividend[s]?\b",
        r"\btax[es]?\b",
        r"\binflation\b",
        r"\bdeflation\b",
        r"\brecession\b",
        r"\bprofit[s]?\b",
        r"\bloss[es]?\b",
        r"\brevenue\b",
        r"\bincome\b",
        r"\bexpense[s]?\b",
        r"\bdebt\b",
        r"\bcredit\b",
        r"\bloan[s]?\b",
        r"\bmortgage[s]?\b",
    ],
    
    # Currency patterns
    "CURRENCY": [
        r"\bUSD\b",
        r"\bEUR\b",
        r"\bGBP\b",
        r"\bJPY\b",
        r"\bCAD\b",
        r"\bAUD\b",
        r"\bCHF\b",
        r"\bCNY\b",
        r"\bBitcoin\b",
        r"\bEthereum\b",
        r"\bDollar[s]?\b",
        r"\bEuro[s]?\b",
        r"\bPound[s]?\b",
        r"\bYen\b",
    ],
    
    # Person patterns (financial professionals)
    "PERSON": [
        r"\b[A-Z][a-z]+ [A-Z][a-z]+ CEO\b",
        r"\b[A-Z][a-z]+ [A-Z][a-z]+ CFO\b",
        r"\b[A-Z][a-z]+ [A-Z][a-z]+ President\b",
        r"\b[A-Z][a-z]+ [A-Z][a-z]+ Chairman\b",
        r"\b[A-Z][a-z]+ [A-Z][a-z]+ Director\b",
        r"\b[A-Z][a-z]+ [A-Z][a-z]+ Manager\b",
    ],
    
    # Location patterns (financial centers)
    "LOCATION": [
        r"\bNew York\b",
        r"\bWall Street\b",
        r"\bLondon\b",
        r"\bTokyo\b",
        r"\bHong Kong\b",
        r"\bSingapore\b",
        r"\bFrankfurt\b",
        r"\bZurich\b",
        r"\bUnited States\b",
        r"\bUnited Kingdom\b",
        r"\bJapan\b",
        r"\bChina\b",
        r"\bGermany\b",
        r"\bSwitzerland\b",
    ],
    
    # Regulation patterns
    "REGULATION": [
        r"\b[A-Z][a-z]+ Act\b",
        r"\b[A-Z][a-z]+ Law\b",
        r"\b[A-Z][a-z]+ Rule[s]?\b",
        r"\b[A-Z][a-z]+ Regulation[s]?\b",
        r"\b[A-Z][a-z]+ Policy\b",
        r"\b[A-Z][a-z]+ Standard[s]?\b",
        r"\bTax Code\b",
        r"\bSecurities Law\b",
        r"\bBanking Law\b",
    ],
    
    # Metric patterns
    "METRIC": [
        r"\bP/E ratio\b",
        r"\bROI\b",
        r"\bROE\b",
        r"\bGDP\b",
        r"\bCPI\b",
        r"\bunemployment rate\b",
        r"\bdebt-to-income ratio\b",
        r"\bloan-to-value ratio\b",
        r"\bmarket cap\b",
        r"\breturn on investment\b",
    ],
}

# Relation Pattern Templates (Enhanced for comprehensive financial text coverage)
RELATION_PATTERNS = {
    "owns": [
        r"(\w+)\s+owns?\s+(\w+)",
        r"(\w+)\s+is\s+owned\s+by\s+(\w+)",
        r"(\w+)\s+ownership\s+of\s+(\w+)",
        r"(\w+)\s+holds?\s+(\w+)",
        r"(\w+)\s+has?\s+(\w+)",
        r"(\w+)\s+possesses?\s+(\w+)",
    ],
    "regulates": [
        r"(\w+)\s+regulates?\s+(\w+)",
        r"(\w+)\s+is\s+regulated\s+by\s+(\w+)",
        r"(\w+)\s+oversees?\s+(\w+)",
        r"(\w+)\s+supervises?\s+(\w+)",
        r"(\w+)\s+governs?\s+(\w+)",
        r"(\w+)\s+controls?\s+(\w+)",
        r"(\w+)\s+rules?\s+(\w+)",
        r"(\w+)\s+guidance\s+(\w+)",
    ],
    "pays": [
        r"(\w+)\s+pays?\s+(\w+)",
        r"(\w+)\s+is\s+paid\s+by\s+(\w+)",
        r"(\w+)\s+payment\s+to\s+(\w+)",
        r"(\w+)\s+compensates?\s+(\w+)",
        r"(\w+)\s+deducts?\s+(\w+)",
        r"(\w+)\s+charges?\s+(\w+)",
        r"(\w+)\s+costs?\s+(\w+)",
        r"(\w+)\s+expenses?\s+(\w+)",
        r"(\w+)\s+taxes?\s+(\w+)",
        r"(\w+)\s+income\s+(\w+)",
    ],
    "invests_in": [
        r"(\w+)\s+invests?\s+in\s+(\w+)",
        r"(\w+)\s+investment\s+in\s+(\w+)",
        r"(\w+)\s+invests?\s+(\w+)",
        r"(\w+)\s+funds?\s+(\w+)",
        r"(\w+)\s+puts?\s+money\s+in\s+(\w+)",
        r"(\w+)\s+allocates?\s+to\s+(\w+)",
    ],
    "manages": [
        r"(\w+)\s+manages?\s+(\w+)",
        r"(\w+)\s+is\s+managed\s+by\s+(\w+)",
        r"(\w+)\s+controls?\s+(\w+)",
        r"(\w+)\s+operates?\s+(\w+)",
        r"(\w+)\s+handles?\s+(\w+)",
        r"(\w+)\s+administers?\s+(\w+)",
    ],
    "affects": [
        r"(\w+)\s+affects?\s+(\w+)",
        r"(\w+)\s+influences?\s+(\w+)",
        r"(\w+)\s+impacts?\s+(\w+)",
        r"(\w+)\s+determines?\s+(\w+)",
        r"(\w+)\s+changes?\s+(\w+)",
        r"(\w+)\s+modifies?\s+(\w+)",
        r"(\w+)\s+alters?\s+(\w+)",
    ],
    "trades": [
        r"(\w+)\s+trades?\s+(\w+)",
        r"(\w+)\s+exchanges?\s+(\w+)",
        r"(\w+)\s+buys?\s+(\w+)",
        r"(\w+)\s+sells?\s+(\w+)",
        r"(\w+)\s+purchases?\s+(\w+)",
        r"(\w+)\s+acquires?\s+(\w+)",
    ],
    "calculates": [
        r"(\w+)\s+calculates?\s+(\w+)",
        r"(\w+)\s+measures?\s+(\w+)",
        r"(\w+)\s+computes?\s+(\w+)",
        r"(\w+)\s+determines?\s+(\w+)",
        r"(\w+)\s+figures?\s+(\w+)",
        r"(\w+)\s+estimates?\s+(\w+)",
    ],
    "provides": [
        r"(\w+)\s+provides?\s+(\w+)",
        r"(\w+)\s+offers?\s+(\w+)",
        r"(\w+)\s+supplies?\s+(\w+)",
        r"(\w+)\s+delivers?\s+(\w+)",
        r"(\w+)\s+gives?\s+(\w+)",
        r"(\w+)\s+allows?\s+(\w+)",
    ],
    "receives": [
        r"(\w+)\s+receives?\s+(\w+)",
        r"(\w+)\s+gets?\s+(\w+)",
        r"(\w+)\s+obtains?\s+(\w+)",
        r"(\w+)\s+collects?\s+(\w+)",
        r"(\w+)\s+earns?\s+(\w+)",
        r"(\w+)\s+gains?\s+(\w+)",
    ],
    "distributes": [
        r"(\w+)\s+distributes?\s+(\w+)",
        r"(\w+)\s+allocates?\s+(\w+)",
        r"(\w+)\s+shares?\s+(\w+)",
        r"(\w+)\s+divides?\s+(\w+)",
        r"(\w+)\s+splits?\s+(\w+)",
    ],
    "requires": [
        r"(\w+)\s+requires?\s+(\w+)",
        r"(\w+)\s+needs?\s+(\w+)",
        r"(\w+)\s+demands?\s+(\w+)",
        r"(\w+)\s+mandates?\s+(\w+)",
    ],
    "includes": [
        r"(\w+)\s+includes?\s+(\w+)",
        r"(\w+)\s+contains?\s+(\w+)",
        r"(\w+)\s+comprises?\s+(\w+)",
        r"(\w+)\s+consists?\s+of\s+(\w+)",
    ],
    "excludes": [
        r"(\w+)\s+excludes?\s+(\w+)",
        r"(\w+)\s+excepts?\s+(\w+)",
        r"(\w+)\s+omits?\s+(\w+)",
    ],
    "compares": [
        r"(\w+)\s+compares?\s+to\s+(\w+)",
        r"(\w+)\s+versus\s+(\w+)",
        r"(\w+)\s+vs\.?\s+(\w+)",
        r"(\w+)\s+against\s+(\w+)",
    ],
    "depends_on": [
        r"(\w+)\s+depends?\s+on\s+(\w+)",
        r"(\w+)\s+relies?\s+on\s+(\w+)",
        r"(\w+)\s+based\s+on\s+(\w+)",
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
    print("🔧 Information Extraction Configuration")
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
