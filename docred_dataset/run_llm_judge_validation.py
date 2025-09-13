#!/usr/bin/env python3
"""
Run DocRED LLM-as-a-Judge Knowledge Graph Validation.
Complete validation pipeline for DocRED information extraction results.
"""

import os
import sys
import time
import json
from typing import Dict, Any

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from llm_judge_config import get_config
from llm_judge_validator import DocREDLLMJudgeValidator

def check_input_files(config: Dict[str, Any]) -> bool:
    """
    Check if all required input files exist.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if all files exist, False otherwise
    """
    input_paths = config["input_paths"]
    
    print("🔍 Checking input files...")
    all_files_exist = True
    
    for file_type, file_path in input_paths.items():
        if os.path.exists(file_path):
            print(f"   ✓ {file_type}: {file_path}")
        else:
            print(f"   ✗ {file_type}: {file_path} (NOT FOUND)")
            all_files_exist = False
    
    return all_files_exist

def create_output_directory(output_path: str):
    """
    Create output directory if it doesn't exist.
    
    Args:
        output_path: Path to the output file
    """
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ Created output directory: {output_dir}")

def run_llm_judge_validation(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run the complete DocRED LLM-as-a-Judge validation pipeline.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Dictionary containing validation results
    """
    print("=" * 60)
    print("🕸️  DOCRED LLM-AS-A-JUDGE VALIDATION")
    print("=" * 60)
    print("Validating DocRED knowledge graph quality using LLM-as-a-Judge")
    print("=" * 60)
    
    # Check input files
    if not check_input_files(config):
        raise FileNotFoundError("Required input files are missing")
    
    # Create output directories
    for output_path in config["output_paths"].values():
        create_output_directory(output_path)
    
    # Initialize validator
    print("\n🕸️  Starting DocRED LLM-as-a-Judge Validation...")
    print("-" * 40)
    
    validator = DocREDLLMJudgeValidator(config)
    
    # Run validation
    start_time = time.time()
    
    try:
        results = validator.run_validation(
            config["input_paths"]["knowledge_graph"],
            config["input_paths"]["ontology"]
        )
        
        # Save results
        validator.save_results(results, config["output_paths"])
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n⏱️  Total validation time: {total_time:.2f} seconds")
        print("✅ DocRED LLM-as-a-Judge validation completed successfully!")
        
        return results
        
    except Exception as e:
        print(f"✗ Validation failed: {e}")
        raise

def print_validation_summary(results: Dict[str, Any]):
    """
    Print a summary of validation results.
    
    Args:
        results: Validation results dictionary
    """
    print("\n" + "=" * 60)
    print("📊 VALIDATION SUMMARY")
    print("=" * 60)
    
    # Overall statistics
    stats = results.get('statistics', {})
    print(f"\n🔢 Overall Statistics:")
    print(f"   • Total Validations: {stats.get('total_validations', 0)}")
    print(f"   • Successful Validations: {stats.get('successful_validations', 0)}")
    print(f"   • Failed Validations: {stats.get('failed_validations', 0)}")
    print(f"   • Average Score: {stats.get('average_scores', {}).get('overall', 0):.2f}")
    print(f"   • Validation Time: {stats.get('validation_time', 0):.2f} seconds")
    
    # Entity validation results
    entity_validations = results.get('entity_validations', [])
    if entity_validations:
        entity_scores = [v['overall_score'] for v in entity_validations if v['overall_score'] > 0]
        avg_entity_score = sum(entity_scores) / len(entity_scores) if entity_scores else 0
        
        print(f"\n🎯 Entity Validation:")
        print(f"   • Entities Validated: {len(entity_validations)}")
        print(f"   • Average Score: {avg_entity_score:.2f}")
        print(f"   • Score Distribution:")
        
        score_ranges = {
            'Excellent (4.5-5.0)': len([s for s in entity_scores if s >= 4.5]),
            'Good (3.5-4.5)': len([s for s in entity_scores if 3.5 <= s < 4.5]),
            'Average (2.5-3.5)': len([s for s in entity_scores if 2.5 <= s < 3.5]),
            'Below Average (1.5-2.5)': len([s for s in entity_scores if 1.5 <= s < 2.5]),
            'Poor (1.0-1.5)': len([s for s in entity_scores if s < 1.5])
        }
        
        for range_name, count in score_ranges.items():
            print(f"     - {range_name}: {count}")
    
    # Relation validation results
    relation_validations = results.get('relation_validations', [])
    if relation_validations:
        relation_scores = [v['overall_score'] for v in relation_validations if v['overall_score'] > 0]
        avg_relation_score = sum(relation_scores) / len(relation_scores) if relation_scores else 0
        
        print(f"\n🔗 Relation Validation:")
        print(f"   • Relations Validated: {len(relation_validations)}")
        print(f"   • Average Score: {avg_relation_score:.2f}")
        print(f"   • Score Distribution:")
        
        score_ranges = {
            'Excellent (4.5-5.0)': len([s for s in relation_scores if s >= 4.5]),
            'Good (3.5-4.5)': len([s for s in relation_scores if 3.5 <= s < 4.5]),
            'Average (2.5-3.5)': len([s for s in relation_scores if 2.5 <= s < 3.5]),
            'Below Average (1.5-2.5)': len([s for s in relation_scores if 1.5 <= s < 2.5]),
            'Poor (1.0-1.5)': len([s for s in relation_scores if s < 1.5])
        }
        
        for range_name, count in score_ranges.items():
            print(f"     - {range_name}: {count}")
    
    # Graph validation results
    graph_validation = results.get('graph_validation', {})
    if graph_validation:
        print(f"\n🕸️  Graph Validation:")
        print(f"   • Overall Score: {graph_validation.get('overall_score', 0):.2f}")
        print(f"   • Strengths: {len(graph_validation.get('strengths', []))}")
        print(f"   • Weaknesses: {len(graph_validation.get('weaknesses', []))}")
        print(f"   • Recommendations: {len(graph_validation.get('recommendations', []))}")
    
    # Sampling information
    sampling_info = results.get('sampling_info', {})
    if sampling_info:
        print(f"\n📊 Sampling Information:")
        print(f"   • Total Entities: {sampling_info.get('total_entities', 0)}")
        print(f"   • Total Relations: {sampling_info.get('total_relations', 0)}")
        print(f"   • Sampled Entities: {sampling_info.get('sampled_entities', 0)}")
        print(f"   • Sampled Relations: {sampling_info.get('sampled_relations', 0)}")
    
    print("\n" + "=" * 60)

def main():
    """Main function to run DocRED LLM-as-a-Judge validation."""
    print("🚀 DocRED LLM-as-a-Judge Knowledge Graph Validation")
    print("=" * 60)
    
    # Load configuration
    config = get_config()
    
    try:
        # Run validation
        results = run_llm_judge_validation(config)
        
        # Print summary
        print_validation_summary(results)
        
        print(f"\n📁 Generated Files:")
        for file_type, file_path in config["output_paths"].items():
            if os.path.exists(file_path):
                print(f"   • {file_type}: {file_path}")
        
        print(f"\n🎉 DocRED LLM-as-a-Judge validation completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Validation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
