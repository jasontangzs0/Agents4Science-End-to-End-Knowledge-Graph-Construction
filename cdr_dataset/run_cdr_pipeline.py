#!/usr/bin/env python3
"""
Complete CDR Pipeline Runner.
Runs the entire CDR knowledge graph construction and validation pipeline.
"""

import os
import sys
import time
import json
from typing import Dict, List

def run_ontology_induction():
    """Run ontology induction."""
    print("🧠 Step 1: Ontology Induction")
    print("=" * 50)
    
    try:
        from ontology_induction import main as ontology_main
        ontology_main()
        return True
    except Exception as e:
        print(f"✗ Ontology induction failed: {e}")
        return False

def run_information_extraction():
    """Run information extraction."""
    print("\n🔍 Step 2: Information Extraction")
    print("=" * 50)
    
    try:
        from ie_pipeline import CDRIEPipeline
        pipeline = CDRIEPipeline()
        pipeline.run_pipeline(sample_size=100)  # Process 100 documents
        return True
    except Exception as e:
        print(f"✗ Information extraction failed: {e}")
        return False

def run_knowledge_graph_construction():
    """Run knowledge graph construction."""
    print("\n🏗️  Step 3: Knowledge Graph Construction")
    print("=" * 50)
    
    try:
        from kg_construction import CDRKnowledgeGraphBuilder
        builder = CDRKnowledgeGraphBuilder()
        builder.run_construction()
        return True
    except Exception as e:
        print(f"✗ Knowledge graph construction failed: {e}")
        return False

def run_llm_judge_validation():
    """Run LLM-as-a-Judge validation."""
    print("\n🧠 Step 4: LLM-as-a-Judge Validation")
    print("=" * 50)
    
    try:
        from llm_judge_validator import CDRLLMJudgeValidator
        validator = CDRLLMJudgeValidator()
        validator.run_validation()
        return True
    except Exception as e:
        print(f"✗ LLM-as-a-Judge validation failed: {e}")
        return False

def estimate_total_cost():
    """Estimate total cost of the pipeline."""
    print("\n💰 Cost Estimation")
    print("=" * 50)
    
    try:
        from llm_judge_config import estimate_cost
        cost_estimate = estimate_cost()
        
        print(f"📊 LLM-as-a-Judge Validation Cost Estimate:")
        print(f"   Total Tokens: {cost_estimate['total_tokens']:,}")
        print(f"   Total Cost: ${cost_estimate['total_cost']:.4f}")
        print(f"   Breakdown:")
        for validation_type, details in cost_estimate['breakdown'].items():
            print(f"     • {validation_type}: {details['samples']} samples, ${details['cost']:.4f}")
        
        return cost_estimate['total_cost']
    except Exception as e:
        print(f"✗ Cost estimation failed: {e}")
        return 0

def generate_final_summary():
    """Generate final pipeline summary."""
    print("\n📊 Final Pipeline Summary")
    print("=" * 50)
    
    summary = {
        'pipeline': 'CDR Knowledge Graph Construction and Validation',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'steps_completed': [],
        'files_created': [],
        'statistics': {}
    }
    
    # Check which steps completed successfully
    if os.path.exists('biomedical_ontology.json'):
        summary['steps_completed'].append('Ontology Induction')
        summary['files_created'].append('biomedical_ontology.json')
    
    if os.path.exists('ie_results.json'):
        summary['steps_completed'].append('Information Extraction')
        summary['files_created'].extend(['extracted_entities.json', 'extracted_relations.json', 'ie_results.json'])
        
        # Load IE statistics
        try:
            with open('ie_results.json', 'r') as f:
                ie_results = json.load(f)
                summary['statistics']['ie'] = ie_results.get('metadata', {})
        except:
            pass
    
    if os.path.exists('cdr_knowledge_graph.json'):
        summary['steps_completed'].append('Knowledge Graph Construction')
        summary['files_created'].extend(['cdr_knowledge_graph.json', 'cdr_knowledge_graph.png'])
        
        # Load KG statistics
        try:
            with open('cdr_knowledge_graph.json', 'r') as f:
                kg_data = json.load(f)
                summary['statistics']['kg'] = kg_data.get('metadata', {})
        except:
            pass
    
    if os.path.exists('llm_judge_statistics.json'):
        summary['steps_completed'].append('LLM-as-a-Judge Validation')
        summary['files_created'].extend(['llm_judge_validation_results.json', 'llm_judge_detailed_analysis.json', 'llm_judge_statistics.json'])
        
        # Load validation statistics
        try:
            with open('llm_judge_statistics.json', 'r') as f:
                validation_stats = json.load(f)
                summary['statistics']['validation'] = validation_stats
        except:
            pass
    
    # Save summary
    with open('cdr_pipeline_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    summary['files_created'].append('cdr_pipeline_summary.json')
    
    # Print summary
    print(f"✅ Pipeline completed successfully!")
    print(f"📋 Steps completed: {len(summary['steps_completed'])}/4")
    for step in summary['steps_completed']:
        print(f"   ✓ {step}")
    
    print(f"\n📁 Files created ({len(summary['files_created'])}):")
    for file in summary['files_created']:
        print(f"   • {file}")
    
    # Print key statistics
    if 'ie' in summary['statistics']:
        ie_stats = summary['statistics']['ie']
        print(f"\n📊 Information Extraction:")
        print(f"   • Documents processed: {ie_stats.get('total_documents', 0)}")
        print(f"   • Entities extracted: {ie_stats.get('total_entities', 0)}")
        print(f"   • Relations extracted: {ie_stats.get('total_relations', 0)}")
    
    if 'kg' in summary['statistics']:
        kg_stats = summary['statistics']['kg']
        print(f"\n🏗️  Knowledge Graph:")
        print(f"   • Nodes: {kg_stats.get('nodes', 0)}")
        print(f"   • Edges: {kg_stats.get('edges', 0)}")
        print(f"   • Density: {kg_stats.get('density', 0):.6f}")
    
    if 'validation' in summary['statistics']:
        val_stats = summary['statistics']['validation']
        if 'validation_summary' in val_stats:
            vs = val_stats['validation_summary']
            print(f"\n🧠 LLM-as-a-Judge Validation:")
            print(f"   • Total validations: {vs.get('total_validations', 0)}")
            print(f"   • Success rate: {vs.get('success_rate', 0) * 100:.1f}%")
        
        if 'quality_metrics' in val_stats:
            qm = val_stats['quality_metrics']
            if 'entity_quality' in qm:
                print(f"   • Entity quality: {qm['entity_quality'].get('avg_score', 0):.2f}/5.0")
            if 'relation_quality' in qm:
                print(f"   • Relation quality: {qm['relation_quality'].get('avg_score', 0):.2f}/5.0")
            if 'graph_quality' in qm:
                print(f"   • Graph quality: {qm['graph_quality'].get('avg_score', 0):.2f}/5.0")
    
    return summary

def main():
    """Main function to run the complete CDR pipeline."""
    print("🚀 CDR Complete Pipeline")
    print("=" * 50)
    print("This pipeline will run:")
    print("1. Ontology Induction (LLM-based)")
    print("2. Information Extraction (Rule-based)")
    print("3. Knowledge Graph Construction")
    print("4. LLM-as-a-Judge Validation")
    print("=" * 50)
    
    # Estimate cost
    total_cost = estimate_total_cost()
    
    if total_cost > 0:
        print(f"\n⚠️  Estimated cost: ${total_cost:.4f}")
        response = input("Continue with the pipeline? (y/n): ")
        if response.lower() != 'y':
            print("Pipeline cancelled.")
            return
    
    start_time = time.time()
    
    # Run pipeline steps
    steps = [
        ("Ontology Induction", run_ontology_induction),
        ("Information Extraction", run_information_extraction),
        ("Knowledge Graph Construction", run_knowledge_graph_construction),
        ("LLM-as-a-Judge Validation", run_llm_judge_validation)
    ]
    
    completed_steps = 0
    
    for step_name, step_function in steps:
        try:
            if step_function():
                completed_steps += 1
                print(f"✅ {step_name} completed successfully")
            else:
                print(f"❌ {step_name} failed")
                break
        except KeyboardInterrupt:
            print(f"\n⚠️  Pipeline interrupted by user")
            break
        except Exception as e:
            print(f"❌ {step_name} failed with error: {e}")
            break
    
    end_time = time.time()
    
    # Generate final summary
    summary = generate_final_summary()
    
    print(f"\n⏱️  Total pipeline time: {end_time - start_time:.2f} seconds")
    print(f"📊 Pipeline completion: {completed_steps}/{len(steps)} steps")
    
    if completed_steps == len(steps):
        print("\n🎉 CDR pipeline completed successfully!")
    else:
        print(f"\n⚠️  Pipeline completed with {len(steps) - completed_steps} step(s) remaining")

if __name__ == "__main__":
    main()
