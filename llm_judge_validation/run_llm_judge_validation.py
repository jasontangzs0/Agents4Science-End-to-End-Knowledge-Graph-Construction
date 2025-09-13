"""
LLM-as-a-Judge Knowledge Graph Validation Pipeline
Stage 5: Benchmarking Framework - LLM-as-a-Judge Validation
"""

import json
import time
import os
from typing import Dict, Any
from datetime import datetime

from llm_judge_validator import LLMJudgeValidator
from llm_judge_config import (
    INPUT_PATHS, OUTPUT_PATHS, LLM_CONFIG, SAMPLING_CONFIG,
    VALIDATION_CRITERIA, QUALITY_METRICS, PROCESSING_CONFIG
)


def check_input_files(config: Dict[str, Any]) -> bool:
    """
    Check if all required input files exist
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if all files exist, False otherwise
    """
    print("🔍 Checking input files...")
    
    required_files = [
        config["input_paths"]["knowledge_graph"],
        config["input_paths"]["ontology"]
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ Found: {file_path}")
        else:
            print(f"✗ Missing: {file_path}")
            all_exist = False
    
    return all_exist


def create_output_directory(output_path: str):
    """
    Create output directory if it doesn't exist
    
    Args:
        output_path: Output file path
    """
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ Created output directory: {output_dir}")


def run_llm_judge_validation(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run the complete LLM-as-a-Judge validation pipeline
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Dictionary containing validation results
    """
    print("=" * 60)
    print("🕸️  LLM-AS-A-JUDGE VALIDATION - Stage 5")
    print("=" * 60)
    print("Validating knowledge graph quality using LLM-as-a-Judge")
    print("=" * 60)
    
    # Check input files
    if not check_input_files(config):
        raise FileNotFoundError("Required input files are missing")
    
    # Create output directories
    for output_path in config["output_paths"].values():
        create_output_directory(output_path)
    
    # Initialize validator
    print("\n🕸️  Starting LLM-as-a-Judge Validation...")
    print("-" * 40)
    
    validator = LLMJudgeValidator(config)
    
    # Run validation
    start_time = time.time()
    
    try:
        results = validator.run_validation(
            kg_path=config["input_paths"]["knowledge_graph"],
            ontology_path=config["input_paths"]["ontology"]
        )
        
        validation_time = time.time() - start_time
        
        # Add metadata
        results["metadata"] = {
            "timestamp": datetime.now().isoformat(),
            "validation_time": validation_time,
            "config": {
                "sampling_config": config["sampling_config"],
                "validation_criteria": config["validation_criteria"],
                "quality_metrics": config["quality_metrics"]
            }
        }
        
        # Save results
        print(f"\n💾 Saving results...")
        validator.save_results(results, config["output_paths"]["validation_results"])
        
        # Save detailed analysis
        detailed_analysis = create_detailed_analysis(results)
        with open(config["output_paths"]["detailed_analysis"], 'w', encoding='utf-8') as f:
            json.dump(detailed_analysis, f, indent=2, ensure_ascii=False)
        
        # Save validation statistics
        validation_stats = create_validation_statistics(results)
        with open(config["output_paths"]["validation_statistics"], 'w', encoding='utf-8') as f:
            json.dump(validation_stats, f, indent=2, ensure_ascii=False)
        
        # Save sampling report
        sampling_report = create_sampling_report(config["sampling_config"])
        with open(config["output_paths"]["sampling_report"], 'w', encoding='utf-8') as f:
            json.dump(sampling_report, f, indent=2, ensure_ascii=False)
        
        # Save quality metrics
        quality_metrics = create_quality_metrics(results)
        with open(config["output_paths"]["quality_metrics"], 'w', encoding='utf-8') as f:
            json.dump(quality_metrics, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Results saved successfully")
        print(f"  - Validation Results: {config['output_paths']['validation_results']}")
        print(f"  - Detailed Analysis: {config['output_paths']['detailed_analysis']}")
        print(f"  - Validation Statistics: {config['output_paths']['validation_statistics']}")
        print(f"  - Sampling Report: {config['output_paths']['sampling_report']}")
        print(f"  - Quality Metrics: {config['output_paths']['quality_metrics']}")
        
        return results
        
    except Exception as e:
        print(f"✗ Error during validation: {e}")
        raise


def create_detailed_analysis(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create detailed analysis of validation results
    
    Args:
        results: Validation results
        
    Returns:
        Detailed analysis dictionary
    """
    analysis = {
        "summary": {
            "total_validations": results["validation_summary"]["total_validations"],
            "success_rate": results["validation_summary"]["successful_validations"] / results["validation_summary"]["total_validations"] * 100,
            "validation_time": results["validation_summary"]["validation_time"],
            "overall_quality_score": calculate_overall_quality_score(results)
        },
        "node_analysis": {
            "total_nodes": results["node_validation"]["total_nodes_validated"],
            "average_score": results["node_validation"]["average_node_score"],
            "score_distribution": analyze_score_distribution(results["node_validation"]["node_results"]),
            "common_issues": analyze_common_issues(results["node_validation"]["node_results"])
        },
        "edge_analysis": {
            "total_edges": results["edge_validation"]["total_edges_validated"],
            "average_score": results["edge_validation"]["average_edge_score"],
            "score_distribution": analyze_score_distribution(results["edge_validation"]["edge_results"]),
            "common_issues": analyze_common_issues(results["edge_validation"]["edge_results"])
        },
        "graph_analysis": {
            "overall_score": results["graph_validation"]["overall_score"],
            "strengths": results["graph_validation"]["strengths"],
            "weaknesses": results["graph_validation"]["weaknesses"],
            "recommendations": results["graph_validation"]["recommendations"]
        }
    }
    
    return analysis


def create_validation_statistics(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create validation statistics
    
    Args:
        results: Validation results
        
    Returns:
        Validation statistics dictionary
    """
    stats = {
        "validation_summary": results["validation_summary"],
        "performance_metrics": {
            "validation_rate": results["validation_summary"]["total_validations"] / results["validation_summary"]["validation_time"],
            "success_rate": results["validation_summary"]["successful_validations"] / results["validation_summary"]["total_validations"] * 100,
            "failure_rate": results["validation_summary"]["failed_validations"] / results["validation_summary"]["total_validations"] * 100
        },
        "quality_metrics": {
            "node_quality": results["node_validation"]["average_node_score"],
            "edge_quality": results["edge_validation"]["average_edge_score"],
            "graph_quality": results["graph_validation"]["overall_score"],
            "overall_quality": calculate_overall_quality_score(results)
        }
    }
    
    return stats


def create_sampling_report(sampling_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create sampling report
    
    Args:
        sampling_config: Sampling configuration
        
    Returns:
        Sampling report dictionary
    """
    report = {
        "sampling_strategy": {
            "total_samples": sampling_config["total_samples"],
            "node_samples": sampling_config["node_samples"],
            "edge_samples": sampling_config["edge_samples"],
            "sampling_methods": sampling_config["sampling_methods"]
        },
        "entity_type_sampling": sampling_config["entity_type_sampling"],
        "relation_type_sampling": sampling_config["relation_type_sampling"],
        "confidence_thresholds": sampling_config["confidence_thresholds"]
    }
    
    return report


def create_quality_metrics(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create quality metrics report
    
    Args:
        results: Validation results
        
    Returns:
        Quality metrics dictionary
    """
    metrics = {
        "overall_quality_score": calculate_overall_quality_score(results),
        "component_scores": {
            "nodes": results["node_validation"]["average_node_score"],
            "edges": results["edge_validation"]["average_edge_score"],
            "graph": results["graph_validation"]["overall_score"]
        },
        "quality_distribution": {
            "excellent": count_quality_level(results, "excellent"),
            "good": count_quality_level(results, "good"),
            "fair": count_quality_level(results, "fair"),
            "poor": count_quality_level(results, "poor")
        },
        "recommendations": results["graph_validation"]["recommendations"]
    }
    
    return metrics


def calculate_overall_quality_score(results: Dict[str, Any]) -> float:
    """
    Calculate overall quality score
    
    Args:
        results: Validation results
        
    Returns:
        Overall quality score
    """
    node_score = results["node_validation"]["average_node_score"]
    edge_score = results["edge_validation"]["average_edge_score"]
    graph_score = results["graph_validation"]["overall_score"]
    
    # Weighted average
    weights = QUALITY_METRICS["scoring_weights"]
    overall_score = (
        node_score * weights["node_quality"] +
        edge_score * weights["edge_quality"] +
        graph_score * weights["graph_quality"]
    )
    
    return overall_score


def analyze_score_distribution(results: list) -> Dict[str, int]:
    """
    Analyze score distribution
    
    Args:
        results: List of validation results
        
    Returns:
        Score distribution dictionary
    """
    distribution = {"excellent": 0, "good": 0, "fair": 0, "poor": 0}
    
    for result in results:
        score = result.get("overall_score", 0.0)
        if score >= QUALITY_METRICS["thresholds"]["excellent"]:
            distribution["excellent"] += 1
        elif score >= QUALITY_METRICS["thresholds"]["good"]:
            distribution["good"] += 1
        elif score >= QUALITY_METRICS["thresholds"]["fair"]:
            distribution["fair"] += 1
        else:
            distribution["poor"] += 1
    
    return distribution


def analyze_common_issues(results: list) -> Dict[str, int]:
    """
    Analyze common issues
    
    Args:
        results: List of validation results
        
    Returns:
        Common issues dictionary
    """
    issue_counts = {}
    
    for result in results:
        issues = result.get("issues", [])
        for issue in issues:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    
    # Sort by frequency
    sorted_issues = sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)
    return dict(sorted_issues[:10])  # Top 10 issues


def count_quality_level(results: Dict[str, Any], level: str) -> int:
    """
    Count items at a specific quality level
    
    Args:
        results: Validation results
        level: Quality level
        
    Returns:
        Count of items at the quality level
    """
    threshold = QUALITY_METRICS["thresholds"][level]
    count = 0
    
    # Count nodes
    for result in results["node_validation"]["node_results"]:
        if result.get("overall_score", 0.0) >= threshold:
            count += 1
    
    # Count edges
    for result in results["edge_validation"]["edge_results"]:
        if result.get("overall_score", 0.0) >= threshold:
            count += 1
    
    return count


def print_validation_summary(results: Dict[str, Any]):
    """
    Print validation summary
    
    Args:
        results: Validation results
    """
    print("\n" + "=" * 60)
    print("📋 LLM-AS-A-JUDGE VALIDATION RESULTS")
    print("=" * 60)
    
    # Basic statistics
    summary = results["validation_summary"]
    print(f"📊 Basic Statistics:")
    print(f"   - Total Validations: {summary['total_validations']}")
    print(f"   - Successful Validations: {summary['successful_validations']}")
    print(f"   - Failed Validations: {summary['failed_validations']}")
    print(f"   - Validation Time: {summary['validation_time']:.2f}s")
    print(f"   - Success Rate: {summary['successful_validations'] / summary['total_validations'] * 100:.1f}%")
    
    # Quality scores
    print(f"\n🎯 Quality Scores:")
    print(f"   - Node Quality: {results['node_validation']['average_node_score']:.2f}")
    print(f"   - Edge Quality: {results['edge_validation']['average_edge_score']:.2f}")
    print(f"   - Graph Quality: {results['graph_validation']['overall_score']:.2f}")
    print(f"   - Overall Quality: {calculate_overall_quality_score(results):.2f}")
    
    # Graph analysis
    graph_analysis = results["graph_validation"]
    print(f"\n🔍 Graph Analysis:")
    print(f"   - Strengths: {len(graph_analysis['strengths'])} identified")
    print(f"   - Weaknesses: {len(graph_analysis['weaknesses'])} identified")
    print(f"   - Recommendations: {len(graph_analysis['recommendations'])} provided")
    
    # Top recommendations
    if graph_analysis["recommendations"]:
        print(f"\n💡 Top Recommendations:")
        for i, rec in enumerate(graph_analysis["recommendations"][:3], 1):
            print(f"   {i}. {rec}")


def main():
    """Main function to run LLM-as-a-Judge validation"""
    # Configuration
    config = {
        "input_paths": INPUT_PATHS,
        "output_paths": OUTPUT_PATHS,
        "sampling_config": SAMPLING_CONFIG,
        "validation_criteria": VALIDATION_CRITERIA,
        "quality_metrics": QUALITY_METRICS,
        "processing_config": PROCESSING_CONFIG
    }
    
    try:
        # Run validation
        results = run_llm_judge_validation(config)
        
        # Print summary
        print_validation_summary(results)
        
        print(f"\n🎉 LLM-as-a-Judge validation completed successfully!")
        print(f"📋 Ready for Stage 6: Human Validation (if needed)")
        
    except Exception as e:
        print(f"✗ Error running LLM-as-a-Judge validation: {e}")
        raise


if __name__ == "__main__":
    main()
