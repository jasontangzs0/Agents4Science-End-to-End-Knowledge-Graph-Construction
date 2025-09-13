#!/usr/bin/env python3
"""
Configuration file for CDR Information Extraction (IE) system.
Adapted for biomedical knowledge extraction from chemical-disease relation data.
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

# Biomedical Entity Patterns
RULE_PATTERNS = {
    "CHEMICAL": [
        # Drug names and chemical compounds
        r"\b[A-Z][a-z]+(?:ine|ol|ide|ate|ium|one|ase|in|an|al)\b",
        r"\b[A-Z][a-z]+(?:mycin|cin|micin|bicin)\b",  # Antibiotics
        r"\b[A-Z][a-z]+(?:pam|zepam|azepam)\b",  # Benzodiazepines
        r"\b[A-Z][a-z]+(?:pril|sartan|olol|pine|zine)\b",  # Common drug suffixes
        r"\b[A-Z][a-z]+(?:cillin|mycin|cycline)\b",  # Antibiotics
        r"\b[A-Z][a-z]+(?:statin|glitazone|formin)\b",  # Diabetes drugs
        r"\b[A-Z][a-z]+(?:oxetine|pram|sertraline)\b",  # Antidepressants
        r"\b[A-Z][a-z]+(?:profen|fen|coxib)\b",  # NSAIDs
        r"\b[A-Z][a-z]+(?:caine|zepine|pine)\b",  # Anesthetics/anticonvulsants
        r"\b[A-Z][a-z]+(?:dipine|pine|sartan)\b",  # Cardiovascular drugs
        # Chemical formulas and compounds
        r"\b[A-Z][a-z]?\d*[A-Z][a-z]?\d*\b",  # Chemical formulas
        r"\b[A-Z][a-z]+(?:chloride|sulfate|nitrate|phosphate)\b",  # Salts
        r"\b[A-Z][a-z]+(?:acid|ester|ether|amine|alcohol)\b",  # Chemical groups
        # Specific chemical patterns
        r"\b[A-Z][a-z]+(?:caffeine|morphine|codeine|heroin)\b",
        r"\b[A-Z][a-z]+(?:insulin|glucose|cholesterol|testosterone)\b",
        r"\b[A-Z][a-z]+(?:vitamin|mineral|supplement)\b",
    ],
    "DISEASE": [
        # Disease patterns
        r"\b[A-Z][a-z]+(?:itis|osis|emia|uria|oma|pathy|syndrome)\b",
        r"\b[A-Z][a-z]+(?:cancer|carcinoma|sarcoma|lymphoma|leukemia)\b",
        r"\b[A-Z][a-z]+(?:diabetes|hypertension|depression|anxiety)\b",
        r"\b[A-Z][a-z]+(?:pneumonia|bronchitis|asthma|emphysema)\b",
        r"\b[A-Z][a-z]+(?:hepatitis|cirrhosis|jaundice|liver disease)\b",
        r"\b[A-Z][a-z]+(?:nephritis|kidney disease|renal failure)\b",
        r"\b[A-Z][a-z]+(?:arthritis|osteoporosis|fracture|injury)\b",
        r"\b[A-Z][a-z]+(?:stroke|heart attack|myocardial infarction)\b",
        r"\b[A-Z][a-z]+(?:seizure|epilepsy|migraine|headache)\b",
        r"\b[A-Z][a-z]+(?:infection|fever|inflammation|swelling)\b",
        # Specific disease terms
        r"\b[A-Z][a-z]+(?:Alzheimer|Parkinson|Huntington|multiple sclerosis)\b",
        r"\b[A-Z][a-z]+(?:tuberculosis|malaria|HIV|AIDS|COVID)\b",
        r"\b[A-Z][a-z]+(?:obesity|anorexia|bulimia|eating disorder)\b",
        r"\b[A-Z][a-z]+(?:autism|ADHD|bipolar|schizophrenia)\b",
    ],
    "BIOLOGICAL_PROCESS": [
        r"\b[A-Z][a-z]+(?:metabolism|synthesis|degradation|breakdown)\b",
        r"\b[A-Z][a-z]+(?:transcription|translation|replication|expression)\b",
        r"\b[A-Z][a-z]+(?:apoptosis|necrosis|proliferation|differentiation)\b",
        r"\b[A-Z][a-z]+(?:inflammation|immune response|allergic reaction)\b",
        r"\b[A-Z][a-z]+(?:oxidation|reduction|phosphorylation|glycosylation)\b",
        r"\b[A-Z][a-z]+(?:signal transduction|cell signaling|pathway)\b",
    ],
    "ORGAN": [
        r"\b[A-Z][a-z]+(?:heart|lung|liver|kidney|brain|stomach|intestine)\b",
        r"\b[A-Z][a-z]+(?:muscle|bone|skin|blood|nerve|tissue)\b",
        r"\b[A-Z][a-z]+(?:eye|ear|nose|mouth|throat|chest|abdomen)\b",
    ],
    "CELL": [
        r"\b[A-Z][a-z]+(?:cell|neuron|lymphocyte|erythrocyte|platelet)\b",
        r"\b[A-Z][a-z]+(?:macrophage|neutrophil|eosinophil|basophil)\b",
        r"\b[A-Z][a-z]+(?:hepatocyte|cardiomyocyte|osteocyte|chondrocyte)\b",
    ],
    "PROTEIN": [
        r"\b[A-Z][a-z]+(?:protein|enzyme|receptor|antibody|hormone)\b",
        r"\b[A-Z][a-z]+(?:kinase|phosphatase|transferase|hydrolase)\b",
        r"\b[A-Z][a-z]+(?:polymerase|ligase|synthase|reductase)\b",
    ],
    "GENE": [
        r"\b[A-Z][a-z]+(?:gene|DNA|RNA|mRNA|tRNA|rRNA)\b",
        r"\b[A-Z][a-z]+(?:chromosome|genome|genotype|phenotype)\b",
        r"\b[A-Z][a-z]+(?:mutation|variant|allele|polymorphism)\b",
    ],
    "SYMPTOM": [
        r"\b[A-Z][a-z]+(?:pain|fever|nausea|vomiting|diarrhea|constipation)\b",
        r"\b[A-Z][a-z]+(?:fatigue|weakness|dizziness|headache|confusion)\b",
        r"\b[A-Z][a-z]+(?:rash|swelling|bleeding|bruising|discoloration)\b",
        r"\b[A-Z][a-z]+(?:cough|sneeze|wheeze|shortness of breath)\b",
    ],
    "TREATMENT": [
        r"\b[A-Z][a-z]+(?:surgery|therapy|treatment|medication|drug)\b",
        r"\b[A-Z][a-z]+(?:chemotherapy|radiotherapy|immunotherapy)\b",
        r"\b[A-Z][a-z]+(?:transplant|graft|implant|prosthesis)\b",
    ],
    "DOSAGE": [
        r"\b\d+(?:\.\d+)?\s*(?:mg|g|ml|l|mcg|units|tablets|capsules)\b",
        r"\b\d+(?:\.\d+)?\s*(?:times|daily|weekly|monthly|yearly)\b",
        r"\b[A-Z][a-z]+(?:oral|intravenous|intramuscular|subcutaneous)\b",
    ],
}

# Biomedical Relation Patterns
RELATION_PATTERNS = {
    "causes": [
        r"(\w+)\s+causes\s+(\w+)",
        r"(\w+)\s+leads\s+to\s+(\w+)",
        r"(\w+)\s+results\s+in\s+(\w+)",
        r"(\w+)\s+induces\s+(\w+)",
        r"(\w+)\s+triggers\s+(\w+)",
    ],
    "treats": [
        r"(\w+)\s+treats\s+(\w+)",
        r"(\w+)\s+therapy\s+for\s+(\w+)",
        r"(\w+)\s+used\s+to\s+treat\s+(\w+)",
        r"(\w+)\s+effective\s+against\s+(\w+)",
        r"(\w+)\s+management\s+of\s+(\w+)",
    ],
    "prevents": [
        r"(\w+)\s+prevents\s+(\w+)",
        r"(\w+)\s+protects\s+against\s+(\w+)",
        r"(\w+)\s+reduces\s+risk\s+of\s+(\w+)",
        r"(\w+)\s+prophylaxis\s+for\s+(\w+)",
    ],
    "induces": [
        r"(\w+)\s+induces\s+(\w+)",
        r"(\w+)\s+stimulates\s+(\w+)",
        r"(\w+)\s+activates\s+(\w+)",
        r"(\w+)\s+promotes\s+(\w+)",
    ],
    "inhibits": [
        r"(\w+)\s+inhibits\s+(\w+)",
        r"(\w+)\s+blocks\s+(\w+)",
        r"(\w+)\s+suppresses\s+(\w+)",
        r"(\w+)\s+reduces\s+(\w+)",
    ],
    "binds_to": [
        r"(\w+)\s+binds\s+to\s+(\w+)",
        r"(\w+)\s+interacts\s+with\s+(\w+)",
        r"(\w+)\s+associates\s+with\s+(\w+)",
        r"(\w+)\s+complexes\s+with\s+(\w+)",
    ],
    "metabolizes": [
        r"(\w+)\s+metabolizes\s+(\w+)",
        r"(\w+)\s+breaks\s+down\s+(\w+)",
        r"(\w+)\s+degrades\s+(\w+)",
        r"(\w+)\s+converts\s+(\w+)",
    ],
    "interacts_with": [
        r"(\w+)\s+interacts\s+with\s+(\w+)",
        r"(\w+)\s+combines\s+with\s+(\w+)",
        r"(\w+)\s+works\s+with\s+(\w+)",
        r"(\w+)\s+cooperates\s+with\s+(\w+)",
    ],
    "contraindicated_with": [
        r"(\w+)\s+contraindicated\s+with\s+(\w+)",
        r"(\w+)\s+incompatible\s+with\s+(\w+)",
        r"(\w+)\s+should\s+not\s+be\s+used\s+with\s+(\w+)",
    ],
    "side_effect_of": [
        r"(\w+)\s+side\s+effect\s+of\s+(\w+)",
        r"(\w+)\s+adverse\s+effect\s+of\s+(\w+)",
        r"(\w+)\s+complication\s+of\s+(\w+)",
    ],
    "therapeutic_effect_of": [
        r"(\w+)\s+therapeutic\s+effect\s+of\s+(\w+)",
        r"(\w+)\s+beneficial\s+effect\s+of\s+(\w+)",
        r"(\w+)\s+positive\s+effect\s+of\s+(\w+)",
    ],
    "mechanism_of_action": [
        r"(\w+)\s+mechanism\s+of\s+action\s+(\w+)",
        r"(\w+)\s+works\s+by\s+(\w+)",
        r"(\w+)\s+acts\s+through\s+(\w+)",
    ],
    "targets": [
        r"(\w+)\s+targets\s+(\w+)",
        r"(\w+)\s+acts\s+on\s+(\w+)",
        r"(\w+)\s+affects\s+(\w+)",
    ],
    "expressed_in": [
        r"(\w+)\s+expressed\s+in\s+(\w+)",
        r"(\w+)\s+found\s+in\s+(\w+)",
        r"(\w+)\s+present\s+in\s+(\w+)",
    ],
    "located_in": [
        r"(\w+)\s+located\s+in\s+(\w+)",
        r"(\w+)\s+situated\s+in\s+(\w+)",
        r"(\w+)\s+positioned\s+in\s+(\w+)",
    ],
    "part_of": [
        r"(\w+)\s+part\s+of\s+(\w+)",
        r"(\w+)\s+component\s+of\s+(\w+)",
        r"(\w+)\s+element\s+of\s+(\w+)",
    ],
    "regulates": [
        r"(\w+)\s+regulates\s+(\w+)",
        r"(\w+)\s+controls\s+(\w+)",
        r"(\w+)\s+modulates\s+(\w+)",
    ],
    "modulates": [
        r"(\w+)\s+modulates\s+(\w+)",
        r"(\w+)\s+influences\s+(\w+)",
        r"(\w+)\s+affects\s+(\w+)",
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
    print("🔧 CDR Information Extraction Configuration")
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

if __name__ == "__main__":
    print_config()
