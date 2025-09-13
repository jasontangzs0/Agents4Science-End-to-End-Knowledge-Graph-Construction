#!/usr/bin/env python3
"""
Run the complete DocRED Information Extraction pipeline.
First induces ontology, then runs entity and relation extraction.
"""

import os
import sys
import time

def main():
    """Run the complete DocRED IE pipeline."""
    print("🚀 DocRED Complete Information Extraction Pipeline")
    print("=" * 60)
    
    # Step 1: Run ontology induction
    print("\n📋 Step 1: Ontology Induction")
    print("-" * 30)
    
    try:
        from ontology_induction import main as run_ontology_induction
        run_ontology_induction()
        print("✅ Ontology induction completed!")
    except Exception as e:
        print(f"✗ Ontology induction failed: {e}")
        print("⚠️ Continuing with default ontology...")
    
    # Check if ontology was created
    if not os.path.exists("general_ontology.json"):
        print("⚠️ No ontology file found. Creating default ontology...")
        create_default_ontology()
    
    # Step 2: Run information extraction
    print("\n🔍 Step 2: Information Extraction")
    print("-" * 30)
    
    try:
        from ie_pipeline import DocREDIEPipeline
        
        # Initialize and run pipeline
        pipeline = DocREDIEPipeline()
        
        # Run on sample first (100 documents)
        print("Running on sample of 100 documents...")
        pipeline.run_full_pipeline(sample_size=100)
        
        print("✅ Information extraction completed!")
        
    except Exception as e:
        print(f"✗ Information extraction failed: {e}")
        return
    
    print("\n🎉 Complete DocRED IE Pipeline finished successfully!")
    print("\n📁 Generated files:")
    print("   • general_ontology.json - Induced ontology")
    print("   • extracted_entities.json - Extracted entities")
    print("   • extracted_relations.json - Extracted relations")
    print("   • ie_results.json - Combined results with statistics")

def create_default_ontology():
    """Create a default ontology if induction fails."""
    default_ontology = {
        "concepts": {
            "PERSON": "People and individuals",
            "ORGANIZATION": "Organizations and institutions", 
            "LOCATION": "Places and locations",
            "EVENT": "Events and occurrences",
            "CONCEPT": "Abstract concepts and ideas",
            "TIME": "Temporal expressions",
            "MISC": "Miscellaneous entities"
        },
        "relations": [
            "located_in", "founded_by", "works_for", "born_in",
            "died_in", "studied_at", "part_of", "related_to",
            "caused_by", "happened_in"
        ]
    }
    
    import json
    with open("general_ontology.json", 'w', encoding='utf-8') as f:
        json.dump(default_ontology, f, indent=2, ensure_ascii=False)
    
    print("✓ Created default ontology")

if __name__ == "__main__":
    main()
