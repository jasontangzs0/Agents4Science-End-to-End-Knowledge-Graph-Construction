#!/usr/bin/env python3
"""
Test script for Information Extraction system.
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_imports():
    """Test that all modules can be imported."""
    print("🔍 Testing IE System Imports")
    print("=" * 40)
    
    try:
        from ie_config import get_config, print_config
        print("✓ ie_config imported successfully")
    except Exception as e:
        print(f"✗ ie_config import failed: {e}")
        return False
    
    try:
        from entity_extractor import EntityExtractor
        print("✓ entity_extractor imported successfully")
    except Exception as e:
        print(f"✗ entity_extractor import failed: {e}")
        return False
    
    try:
        from relation_extractor import RelationExtractor
        print("✓ relation_extractor imported successfully")
    except Exception as e:
        print(f"✗ relation_extractor import failed: {e}")
        return False
    
    try:
        from ie_pipeline import IEPipeline
        print("✓ ie_pipeline imported successfully")
    except Exception as e:
        print(f"✗ ie_pipeline import failed: {e}")
        return False
    
    return True

def test_config():
    """Test configuration loading."""
    print("\n🔧 Testing Configuration")
    print("=" * 40)
    
    try:
        from ie_config import get_config, print_config
        
        config = get_config()
        print(f"✓ Configuration loaded with {len(config)} sections")
        
        # Test key sections
        required_sections = ['processing', 'entity', 'relation', 'sampling', 'output']
        for section in required_sections:
            if section in config:
                print(f"✓ {section} section present")
            else:
                print(f"✗ {section} section missing")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False

def test_ontology_loading():
    """Test ontology loading."""
    print("\n📋 Testing Ontology Loading")
    print("=" * 40)
    
    try:
        import json
        
        # Check if ontology file exists
        ontology_path = "../financial_ontology.json"
        if not os.path.exists(ontology_path):
            print(f"✗ Ontology file not found: {ontology_path}")
            return False
        
        # Load ontology
        with open(ontology_path, 'r') as f:
            ontology = json.load(f)
        
        print(f"✓ Ontology loaded successfully")
        print(f"  - Concept types: {len(ontology.get('concepts', {}))}")
        print(f"  - Relation types: {len(ontology.get('relations', []))}")
        
        return True
        
    except Exception as e:
        print(f"✗ Ontology loading failed: {e}")
        return False

def test_entity_extractor():
    """Test entity extractor initialization."""
    print("\n🔍 Testing Entity Extractor")
    print("=" * 40)
    
    try:
        from entity_extractor import EntityExtractor
        
        # Initialize extractor
        extractor = EntityExtractor()
        print("✓ Entity extractor initialized successfully")
        
        # Test rule-based extraction
        sample_text = "Apple Inc. is a technology company. The Federal Reserve regulates monetary policy."
        entities = extractor.extract_entities_rule_based(sample_text)
        
        print(f"✓ Rule-based extraction test completed")
        print(f"  - Found {sum(len(entities) for entities in entities.values())} entities")
        
        return True
        
    except Exception as e:
        print(f"✗ Entity extractor test failed: {e}")
        return False

def test_relation_extractor():
    """Test relation extractor initialization."""
    print("\n🔗 Testing Relation Extractor")
    print("=" * 40)
    
    try:
        from relation_extractor import RelationExtractor
        
        # Initialize extractor
        extractor = RelationExtractor()
        print("✓ Relation extractor initialized successfully")
        
        # Test with mock entities
        sample_entities = {
            'ORGANIZATION': [
                {'text': 'Apple Inc.', 'concept_type': 'ORGANIZATION', 'confidence': 0.9},
                {'text': 'Federal Reserve', 'concept_type': 'ORGANIZATION', 'confidence': 0.9},
            ]
        }
        
        sample_text = "Apple Inc. owns several subsidiaries. The Federal Reserve regulates monetary policy."
        relations = extractor.extract_relations_pattern_based(sample_text, sample_entities)
        
        print(f"✓ Pattern-based extraction test completed")
        print(f"  - Found {len(relations)} relations")
        
        return True
        
    except Exception as e:
        print(f"✗ Relation extractor test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Information Extraction System Tests")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config,
        test_ontology_loading,
        test_entity_extractor,
        test_relation_extractor,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! IE system is ready to run.")
        print("🚀 Run: python ie_pipeline.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    main()
