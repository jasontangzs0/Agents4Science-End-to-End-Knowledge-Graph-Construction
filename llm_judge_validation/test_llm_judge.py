"""
Test script for LLM-as-a-Judge Knowledge Graph Validation System
Stage 5: Benchmarking Framework - LLM-as-a-Judge Validation
"""

import json
import time
from typing import Dict, Any

from llm_judge_validator import LLMJudgeValidator
from llm_judge_config import SAMPLING_CONFIG, VALIDATION_CRITERIA


def create_sample_knowledge_graph() -> Dict[str, Any]:
    """
    Create a sample knowledge graph for testing
    
    Returns:
        Sample knowledge graph dictionary
    """
    sample_kg = {
        "nodes": [
            {
                "id": "node_1",
                "label": "Apple Inc.",
                "properties": {
                    "concept_type": "ORGANIZATION",
                    "confidence": 0.95,
                    "document_ids": [1, 2, 3]
                }
            },
            {
                "id": "node_2",
                "label": "iPhone",
                "properties": {
                    "concept_type": "FINANCIAL_INSTRUMENT",
                    "confidence": 0.90,
                    "document_ids": [1, 4]
                }
            },
            {
                "id": "node_3",
                "label": "Tim Cook",
                "properties": {
                    "concept_type": "PERSON",
                    "confidence": 0.85,
                    "document_ids": [2, 5]
                }
            },
            {
                "id": "node_4",
                "label": "Revenue",
                "properties": {
                    "concept_type": "METRIC",
                    "confidence": 0.80,
                    "document_ids": [3, 6]
                }
            },
            {
                "id": "node_5",
                "label": "USD",
                "properties": {
                    "concept_type": "CURRENCY",
                    "confidence": 0.75,
                    "document_ids": [4, 7]
                }
            }
        ],
        "edges": [
            {
                "id": "edge_1",
                "source": "node_1",
                "target": "node_2",
                "properties": {
                    "relation_type": "owns",
                    "confidence": 0.90,
                    "document_ids": [1]
                }
            },
            {
                "id": "edge_2",
                "source": "node_3",
                "target": "node_1",
                "properties": {
                    "relation_type": "manages",
                    "confidence": 0.85,
                    "document_ids": [2]
                }
            },
            {
                "id": "edge_3",
                "source": "node_1",
                "target": "node_4",
                "properties": {
                    "relation_type": "calculates",
                    "confidence": 0.80,
                    "document_ids": [3]
                }
            },
            {
                "id": "edge_4",
                "source": "node_4",
                "target": "node_5",
                "properties": {
                    "relation_type": "measured_in",
                    "confidence": 0.75,
                    "document_ids": [4]
                }
            }
        ]
    }
    
    return sample_kg


def create_sample_ontology() -> Dict[str, Any]:
    """
    Create a sample ontology for testing
    
    Returns:
        Sample ontology dictionary
    """
    sample_ontology = {
        "concept_types": [
            "ORGANIZATION",
            "PERSON",
            "FINANCIAL_INSTRUMENT",
            "METRIC",
            "CURRENCY"
        ],
        "relation_types": [
            "owns",
            "manages",
            "calculates",
            "measured_in",
            "invests_in"
        ]
    }
    
    return sample_ontology


def test_node_validation():
    """Test node validation functionality"""
    print("🧪 Testing Node Validation...")
    
    # Create sample data
    sample_kg = create_sample_knowledge_graph()
    sample_ontology = create_sample_ontology()
    
    # Initialize validator
    validator = LLMJudgeValidator()
    
    # Test node validation
    test_node = sample_kg["nodes"][0]  # Apple Inc.
    
    print(f"  Testing node: {test_node['label']} ({test_node['properties']['concept_type']})")
    
    try:
        result = validator.validate_node(test_node, "This is a test context for validation.")
        
        print(f"  ✓ Node validation completed")
        print(f"    - Overall Score: {result.overall_score:.2f}")
        print(f"    - Reasoning: {result.reasoning[:100]}...")
        print(f"    - Issues: {len(result.issues)} found")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Node validation failed: {e}")
        return False


def test_edge_validation():
    """Test edge validation functionality"""
    print("🧪 Testing Edge Validation...")
    
    # Create sample data
    sample_kg = create_sample_knowledge_graph()
    sample_ontology = create_sample_ontology()
    
    # Initialize validator
    validator = LLMJudgeValidator()
    
    # Create node lookup
    node_lookup = {node['id']: node for node in sample_kg["nodes"]}
    
    # Test edge validation
    test_edge = sample_kg["edges"][0]  # Apple Inc. owns iPhone
    
    print(f"  Testing edge: {test_edge['source']} --[{test_edge['properties']['relation_type']}]--> {test_edge['target']}")
    
    try:
        result = validator.validate_edge(test_edge, node_lookup, "This is a test context for validation.")
        
        print(f"  ✓ Edge validation completed")
        print(f"    - Overall Score: {result.overall_score:.2f}")
        print(f"    - Reasoning: {result.reasoning[:100]}...")
        print(f"    - Issues: {len(result.issues)} found")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Edge validation failed: {e}")
        return False


def test_graph_validation():
    """Test graph validation functionality"""
    print("🧪 Testing Graph Validation...")
    
    # Create sample data
    sample_kg = create_sample_knowledge_graph()
    sample_ontology = create_sample_ontology()
    
    # Initialize validator
    validator = LLMJudgeValidator()
    
    try:
        result = validator.validate_graph(sample_kg, sample_ontology)
        
        print(f"  ✓ Graph validation completed")
        print(f"    - Overall Score: {result.overall_score:.2f}")
        print(f"    - Reasoning: {result.reasoning[:100]}...")
        print(f"    - Strengths: {len(result.strengths)} identified")
        print(f"    - Weaknesses: {len(result.weaknesses)} identified")
        print(f"    - Recommendations: {len(result.recommendations)} provided")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Graph validation failed: {e}")
        return False


def test_sampling():
    """Test sampling functionality"""
    print("🧪 Testing Sampling...")
    
    # Create sample data
    sample_kg = create_sample_knowledge_graph()
    
    # Initialize validator
    validator = LLMJudgeValidator()
    
    try:
        # Test node sampling
        sampled_nodes = validator.sample_nodes(sample_kg["nodes"], SAMPLING_CONFIG)
        print(f"  ✓ Node sampling: {len(sampled_nodes)} nodes sampled from {len(sample_kg['nodes'])} total")
        
        # Test edge sampling
        sampled_edges = validator.sample_edges(sample_kg["edges"], SAMPLING_CONFIG)
        print(f"  ✓ Edge sampling: {len(sampled_edges)} edges sampled from {len(sample_kg['edges'])} total")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Sampling failed: {e}")
        return False


def test_full_validation():
    """Test full validation pipeline"""
    print("🧪 Testing Full Validation Pipeline...")
    
    # Create sample data
    sample_kg = create_sample_knowledge_graph()
    sample_ontology = create_sample_ontology()
    
    # Save sample data to temporary files
    with open("temp_sample_kg.json", "w") as f:
        json.dump(sample_kg, f, indent=2)
    
    with open("temp_sample_ontology.json", "w") as f:
        json.dump(sample_ontology, f, indent=2)
    
    # Initialize validator
    validator = LLMJudgeValidator()
    
    try:
        # Run full validation
        results = validator.run_validation("temp_sample_kg.json", "temp_sample_ontology.json")
        
        print(f"  ✓ Full validation completed")
        print(f"    - Total Validations: {results['validation_summary']['total_validations']}")
        print(f"    - Success Rate: {results['validation_summary']['successful_validations'] / results['validation_summary']['total_validations'] * 100:.1f}%")
        print(f"    - Validation Time: {results['validation_summary']['validation_time']:.2f}s")
        print(f"    - Average Node Score: {results['node_validation']['average_node_score']:.2f}")
        print(f"    - Average Edge Score: {results['edge_validation']['average_edge_score']:.2f}")
        print(f"    - Graph Score: {results['graph_validation']['overall_score']:.2f}")
        
        # Save results
        validator.save_results(results, "temp_validation_results.json")
        print(f"  ✓ Results saved to temp_validation_results.json")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Full validation failed: {e}")
        return False
    
    finally:
        # Clean up temporary files
        import os
        for temp_file in ["temp_sample_kg.json", "temp_sample_ontology.json", "temp_validation_results.json"]:
            if os.path.exists(temp_file):
                os.remove(temp_file)


def main():
    """Main test function"""
    print("=" * 60)
    print("🧪 LLM-AS-A-JUDGE VALIDATION SYSTEM TEST")
    print("=" * 60)
    
    test_results = []
    
    # Run tests
    test_results.append(("Node Validation", test_node_validation()))
    test_results.append(("Edge Validation", test_edge_validation()))
    test_results.append(("Graph Validation", test_graph_validation()))
    test_results.append(("Sampling", test_sampling()))
    test_results.append(("Full Validation", test_full_validation()))
    
    # Print results
    print("\n" + "=" * 60)
    print("📋 TEST RESULTS")
    print("=" * 60)
    
    passed = 0
    total = len(test_results)
    
    for test_name, result in test_results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! LLM-as-a-Judge system is ready.")
    else:
        print("⚠️  Some tests failed. Please check the system.")


if __name__ == "__main__":
    main()
