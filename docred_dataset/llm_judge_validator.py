#!/usr/bin/env python3
"""
LLM-as-a-Judge Validator for DocRED Knowledge Graph Validation.
Validates the quality of extracted entities and relations using LLM evaluation.
"""

import json
import time
import random
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from collections import defaultdict, Counter
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrouter_llm_interaction import OpenRouterLLM
from llm_judge_config import get_config

@dataclass
class ValidationResult:
    """Data structure for individual validation results."""
    item_id: str
    item_type: str  # 'entity' or 'relation'
    item_data: Dict[str, Any]
    scores: Dict[str, float]
    overall_score: float
    reasoning: str
    issues: List[str]
    recommendations: List[str]
    timestamp: str

@dataclass
class GraphValidationResult:
    """Data structure for graph-level validation results."""
    graph_stats: Dict[str, Any]
    scores: Dict[str, float]
    overall_score: float
    reasoning: str
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]
    timestamp: str

class DocREDLLMJudgeValidator:
    """
    LLM-as-a-Judge system for validating DocRED knowledge graph quality.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the LLM-as-a-Judge validator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config()
        self.llm = OpenRouterLLM()
        self.validation_results: List[ValidationResult] = []
        self.graph_validation_result: Optional[GraphValidationResult] = None
        self.stats = {
            "total_validations": 0,
            "successful_validations": 0,
            "failed_validations": 0,
            "average_scores": {},
            "validation_time": 0
        }
    
    def load_extraction_results(self, results_path: str) -> Dict[str, Any]:
        """
        Load the IE results from JSON file.
        
        Args:
            results_path: Path to the IE results JSON file
            
        Returns:
            Dictionary containing the extraction results
        """
        try:
            with open(results_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
            
            entities = results.get('entities', [])
            relations = results.get('relations', [])
            statistics = results.get('statistics', {})
            
            print(f"✓ Loaded extraction results:")
            print(f"   • Entities: {len(entities)}")
            print(f"   • Relations: {len(relations)}")
            print(f"   • Statistics: {len(statistics)} metrics")
            
            return {
                'entities': entities,
                'relations': relations,
                'statistics': statistics
            }
            
        except Exception as e:
            print(f"✗ Error loading extraction results: {e}")
            raise
    
    def load_ontology(self, ontology_path: str) -> Dict[str, Any]:
        """
        Load the ontology from JSON file.
        
        Args:
            ontology_path: Path to the ontology JSON file
            
        Returns:
            Dictionary containing the ontology data
        """
        try:
            with open(ontology_path, 'r', encoding='utf-8') as f:
                ontology = json.load(f)
            
            concepts = ontology.get('concepts', {})
            relations = ontology.get('relations', [])
            
            print(f"✓ Loaded ontology:")
            print(f"   • Concept types: {len(concepts)}")
            print(f"   • Relation types: {len(relations)}")
            
            return ontology
            
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            raise
    
    def sample_entities(self, entities: List[Dict[str, Any]], sampling_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Sample entities for validation using stratified sampling.
        
        Args:
            entities: List of all entities
            sampling_config: Sampling configuration
            
        Returns:
            List of sampled entities
        """
        entity_type_sampling = sampling_config.get('entity_type_sampling', {})
        total_samples = sampling_config.get('entity_samples', 25)
        
        # Group entities by type
        entities_by_type = defaultdict(list)
        for entity in entities:
            entity_type = entity.get('type', 'UNKNOWN')
            entities_by_type[entity_type].append(entity)
        
        # Sample from each type
        sampled_entities = []
        for entity_type, count in entity_type_sampling.items():
            if entity_type in entities_by_type:
                available_entities = entities_by_type[entity_type]
                sample_count = min(count, len(available_entities))
                sampled = random.sample(available_entities, sample_count)
                sampled_entities.extend(sampled)
        
        # Fill remaining slots with random sampling
        remaining_slots = total_samples - len(sampled_entities)
        if remaining_slots > 0:
            all_entities = [e for e in entities if e not in sampled_entities]
            if all_entities:
                additional_samples = random.sample(all_entities, min(remaining_slots, len(all_entities)))
                sampled_entities.extend(additional_samples)
        
        print(f"✓ Sampled {len(sampled_entities)} entities for validation")
        return sampled_entities
    
    def sample_relations(self, relations: List[Dict[str, Any]], sampling_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Sample relations for validation using stratified sampling.
        
        Args:
            relations: List of all relations
            sampling_config: Sampling configuration
            
        Returns:
            List of sampled relations
        """
        relation_type_sampling = sampling_config.get('relation_type_sampling', {})
        total_samples = sampling_config.get('relation_samples', 25)
        
        # Group relations by type
        relations_by_type = defaultdict(list)
        for relation in relations:
            relation_type = relation.get('relation', 'UNKNOWN')
            relations_by_type[relation_type].append(relation)
        
        # Sample from each type
        sampled_relations = []
        for relation_type, count in relation_type_sampling.items():
            if relation_type in relations_by_type:
                available_relations = relations_by_type[relation_type]
                sample_count = min(count, len(available_relations))
                sampled = random.sample(available_relations, sample_count)
                sampled_relations.extend(sampled)
        
        # Fill remaining slots with random sampling
        remaining_slots = total_samples - len(sampled_relations)
        if remaining_slots > 0:
            all_relations = [r for r in relations if r not in sampled_relations]
            if all_relations:
                additional_samples = random.sample(all_relations, min(remaining_slots, len(all_relations)))
                sampled_relations.extend(additional_samples)
        
        print(f"✓ Sampled {len(sampled_relations)} relations for validation")
        return sampled_relations
    
    def validate_entity(self, entity: Dict[str, Any], document_context: str = "") -> ValidationResult:
        """
        Validate a single entity using LLM.
        
        Args:
            entity: Entity data to validate
            document_context: Context from the document
            
        Returns:
            ValidationResult object
        """
        prompt_template = self.config['validation_prompts']['entity_validation']
        
        # Prepare prompt data
        prompt_data = {
            'document_title': entity.get('document_title', 'Unknown'),
            'document_context': document_context[:500],  # Limit context length
            'entity_text': entity.get('text', ''),
            'entity_type': entity.get('type', 'UNKNOWN'),
            'confidence': entity.get('confidence', 0.0)
        }
        
        prompt = prompt_template.format(**prompt_data)
        
        try:
            response = self.llm.simple_chat(prompt)
            validation_data = self._parse_validation_response(response)
            
            result = ValidationResult(
                item_id=f"entity_{entity.get('text', 'unknown')}",
                item_type='entity',
                item_data=entity,
                scores=validation_data.get('scores', {}),
                overall_score=validation_data.get('overall_score', 0.0),
                reasoning=validation_data.get('reasoning', ''),
                issues=validation_data.get('issues', []),
                recommendations=validation_data.get('recommendations', []),
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
            
            return result
            
        except Exception as e:
            print(f"✗ Entity validation failed: {e}")
            return ValidationResult(
                item_id=f"entity_{entity.get('text', 'unknown')}",
                item_type='entity',
                item_data=entity,
                scores={},
                overall_score=0.0,
                reasoning=f"Validation failed: {e}",
                issues=["Validation failed"],
                recommendations=["Retry validation"],
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
    
    def validate_relation(self, relation: Dict[str, Any], document_context: str = "") -> ValidationResult:
        """
        Validate a single relation using LLM.
        
        Args:
            relation: Relation data to validate
            document_context: Context from the document
            
        Returns:
            ValidationResult object
        """
        prompt_template = self.config['validation_prompts']['relation_validation']
        
        # Prepare prompt data
        prompt_data = {
            'document_title': relation.get('document_title', 'Unknown'),
            'document_context': document_context[:500],  # Limit context length
            'head_entity': relation.get('head', ''),
            'head_type': relation.get('head_type', 'UNKNOWN'),
            'tail_entity': relation.get('tail', ''),
            'tail_type': relation.get('tail_type', 'UNKNOWN'),
            'relation': relation.get('relation', ''),
            'evidence': relation.get('evidence', ''),
            'confidence': relation.get('confidence', 0.0)
        }
        
        prompt = prompt_template.format(**prompt_data)
        
        try:
            response = self.llm.simple_chat(prompt)
            validation_data = self._parse_validation_response(response)
            
            result = ValidationResult(
                item_id=f"relation_{relation.get('head', '')}_{relation.get('relation', '')}_{relation.get('tail', '')}",
                item_type='relation',
                item_data=relation,
                scores=validation_data.get('scores', {}),
                overall_score=validation_data.get('overall_score', 0.0),
                reasoning=validation_data.get('reasoning', ''),
                issues=validation_data.get('issues', []),
                recommendations=validation_data.get('recommendations', []),
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
            
            return result
            
        except Exception as e:
            print(f"✗ Relation validation failed: {e}")
            return ValidationResult(
                item_id=f"relation_{relation.get('head', '')}_{relation.get('relation', '')}_{relation.get('tail', '')}",
                item_type='relation',
                item_data=relation,
                scores={},
                overall_score=0.0,
                reasoning=f"Validation failed: {e}",
                issues=["Validation failed"],
                recommendations=["Retry validation"],
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
    
    def validate_graph(self, results: Dict[str, Any]) -> GraphValidationResult:
        """
        Validate the overall knowledge graph quality.
        
        Args:
            results: Complete extraction results
            
        Returns:
            GraphValidationResult object
        """
        prompt_template = self.config['validation_prompts']['graph_validation']
        
        # Prepare graph statistics
        stats = results.get('statistics', {})
        entities = results.get('entities', [])
        relations = results.get('relations', [])
        
        # Get entity and relation type distributions
        entity_types = stats.get('entity_types', {})
        relation_types = stats.get('relation_types', {})
        
        # Sample some entities and relations for context
        sample_entities = random.sample(entities, min(10, len(entities)))
        sample_relations = random.sample(relations, min(10, len(relations)))
        
        prompt_data = {
            'total_entities': stats.get('total_entities', 0),
            'total_relations': stats.get('total_relations', 0),
            'entity_types': list(entity_types.keys()),
            'relation_types': list(relation_types.keys()),
            'sample_entities': [f"{e.get('text', '')} ({e.get('type', '')})" for e in sample_entities],
            'sample_relations': [f"{r.get('head', '')} --[{r.get('relation', '')}]--> {r.get('tail', '')}" for r in sample_relations]
        }
        
        prompt = prompt_template.format(**prompt_data)
        
        try:
            response = self.llm.simple_chat(prompt)
            validation_data = self._parse_validation_response(response)
            
            result = GraphValidationResult(
                graph_stats=stats,
                scores=validation_data.get('scores', {}),
                overall_score=validation_data.get('overall_score', 0.0),
                reasoning=validation_data.get('reasoning', ''),
                strengths=validation_data.get('strengths', []),
                weaknesses=validation_data.get('weaknesses', []),
                recommendations=validation_data.get('recommendations', []),
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
            
            return result
            
        except Exception as e:
            print(f"✗ Graph validation failed: {e}")
            return GraphValidationResult(
                graph_stats=stats,
                scores={},
                overall_score=0.0,
                reasoning=f"Validation failed: {e}",
                strengths=[],
                weaknesses=["Validation failed"],
                recommendations=["Retry validation"],
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
    
    def _parse_validation_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM validation response.
        
        Args:
            response: Raw LLM response
            
        Returns:
            Parsed validation data
        """
        try:
            # Try to extract JSON from response
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                json_str = response
            
            # Parse JSON
            validation_data = json.loads(json_str)
            
            # Extract scores (excluding overall_score)
            scores = {k: v for k, v in validation_data.items() 
                     if k not in ['overall_score', 'reasoning', 'issues', 'recommendations', 'strengths', 'weaknesses']}
            
            return {
                'scores': scores,
                'overall_score': validation_data.get('overall_score', 0.0),
                'reasoning': validation_data.get('reasoning', ''),
                'issues': validation_data.get('issues', []),
                'recommendations': validation_data.get('recommendations', []),
                'strengths': validation_data.get('strengths', []),
                'weaknesses': validation_data.get('weaknesses', [])
            }
            
        except Exception as e:
            print(f"✗ Response parsing failed: {e}")
            return {
                'scores': {},
                'overall_score': 0.0,
                'reasoning': f"Parsing failed: {e}",
                'issues': ["Response parsing failed"],
                'recommendations': ["Improve response format"]
            }
    
    def run_validation(self, results_path: str, ontology_path: str) -> Dict[str, Any]:
        """
        Run complete LLM-as-a-Judge validation.
        
        Args:
            results_path: Path to IE results JSON file
            ontology_path: Path to ontology JSON file
            
        Returns:
            Dictionary containing validation results
        """
        start_time = time.time()
        
        print("🕸️ Starting DocRED LLM-as-a-Judge Validation...")
        print("=" * 60)
        
        # Load data
        results = self.load_extraction_results(results_path)
        ontology = self.load_ontology(ontology_path)
        
        # Sample items for validation
        entities = results.get('entities', [])
        relations = results.get('relations', [])
        
        sampling_config = self.config['sampling_config']
        sampled_entities = self.sample_entities(entities, sampling_config)
        sampled_relations = self.sample_relations(relations, sampling_config)
        
        # Validate entities
        print(f"\n🔍 Validating {len(sampled_entities)} entities...")
        entity_results = []
        for i, entity in enumerate(sampled_entities):
            print(f"  [{i+1}/{len(sampled_entities)}] Validating entity: {entity.get('text', 'Unknown')} ({entity.get('type', 'Unknown')})")
            
            result = self.validate_entity(entity)
            entity_results.append(result)
            self.validation_results.append(result)
            
            print(f"    ✓ Score: {result.overall_score:.2f} | Issues: {len(result.issues)}")
            
            # Add delay to avoid rate limiting
            time.sleep(1.0)
        
        # Validate relations
        print(f"\n🔗 Validating {len(sampled_relations)} relations...")
        relation_results = []
        for i, relation in enumerate(sampled_relations):
            print(f"  [{i+1}/{len(sampled_relations)}] Validating relation: {relation.get('head', '')} --[{relation.get('relation', '')}]--> {relation.get('tail', '')}")
            
            result = self.validate_relation(relation)
            relation_results.append(result)
            self.validation_results.append(result)
            
            print(f"    ✓ Score: {result.overall_score:.2f} | Issues: {len(result.issues)}")
            
            # Add delay to avoid rate limiting
            time.sleep(1.0)
        
        # Validate overall graph
        print(f"\n🕸️ Validating overall knowledge graph...")
        graph_result = self.validate_graph(results)
        self.graph_validation_result = graph_result
        
        print(f"    ✓ Overall Score: {graph_result.overall_score:.2f}")
        
        # Calculate statistics
        end_time = time.time()
        self.stats['validation_time'] = end_time - start_time
        self.stats['total_validations'] = len(self.validation_results)
        self.stats['successful_validations'] = len([r for r in self.validation_results if r.overall_score > 0])
        self.stats['failed_validations'] = len([r for r in self.validation_results if r.overall_score == 0])
        
        # Calculate average scores
        if self.validation_results:
            all_scores = [r.overall_score for r in self.validation_results if r.overall_score > 0]
            self.stats['average_scores']['overall'] = sum(all_scores) / len(all_scores) if all_scores else 0
        
        # Prepare results
        validation_results = {
            'entity_validations': [self._result_to_dict(r) for r in entity_results],
            'relation_validations': [self._result_to_dict(r) for r in relation_results],
            'graph_validation': self._graph_result_to_dict(graph_result),
            'statistics': self.stats,
            'sampling_info': {
                'total_entities': len(entities),
                'total_relations': len(relations),
                'sampled_entities': len(sampled_entities),
                'sampled_relations': len(sampled_relations)
            }
        }
        
        return validation_results
    
    def _result_to_dict(self, result: ValidationResult) -> Dict[str, Any]:
        """Convert ValidationResult to dictionary."""
        return {
            'item_id': result.item_id,
            'item_type': result.item_type,
            'item_data': result.item_data,
            'scores': result.scores,
            'overall_score': result.overall_score,
            'reasoning': result.reasoning,
            'issues': result.issues,
            'recommendations': result.recommendations,
            'timestamp': result.timestamp
        }
    
    def _graph_result_to_dict(self, result: GraphValidationResult) -> Dict[str, Any]:
        """Convert GraphValidationResult to dictionary."""
        return {
            'graph_stats': result.graph_stats,
            'scores': result.scores,
            'overall_score': result.overall_score,
            'reasoning': result.reasoning,
            'strengths': result.strengths,
            'weaknesses': result.weaknesses,
            'recommendations': result.recommendations,
            'timestamp': result.timestamp
        }
    
    def save_results(self, results: Dict[str, Any], output_paths: Dict[str, str]):
        """Save validation results to files."""
        print(f"\n💾 Saving validation results...")
        
        # Save main results
        with open(output_paths['validation_results'], 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved validation results to {output_paths['validation_results']}")
        
        # Save detailed analysis
        detailed_analysis = {
            'entity_analysis': self._analyze_entity_results(results['entity_validations']),
            'relation_analysis': self._analyze_relation_results(results['relation_validations']),
            'graph_analysis': results['graph_validation'],
            'recommendations': self._generate_recommendations(results)
        }
        
        with open(output_paths['detailed_analysis'], 'w', encoding='utf-8') as f:
            json.dump(detailed_analysis, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved detailed analysis to {output_paths['detailed_analysis']}")
        
        # Save statistics
        with open(output_paths['validation_statistics'], 'w', encoding='utf-8') as f:
            json.dump(results['statistics'], f, indent=2, ensure_ascii=False)
        print(f"✓ Saved validation statistics to {output_paths['validation_statistics']}")
    
    def _analyze_entity_results(self, entity_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze entity validation results."""
        if not entity_results:
            return {}
        
        scores = [r['overall_score'] for r in entity_results if r['overall_score'] > 0]
        entity_types = Counter(r['item_data'].get('type', 'UNKNOWN') for r in entity_results)
        
        return {
            'total_validated': len(entity_results),
            'average_score': sum(scores) / len(scores) if scores else 0,
            'score_distribution': {
                'excellent': len([s for s in scores if s >= 4.5]),
                'good': len([s for s in scores if 3.5 <= s < 4.5]),
                'average': len([s for s in scores if 2.5 <= s < 3.5]),
                'below_average': len([s for s in scores if 1.5 <= s < 2.5]),
                'poor': len([s for s in scores if s < 1.5])
            },
            'entity_type_performance': dict(entity_types),
            'common_issues': self._get_common_issues(entity_results)
        }
    
    def _analyze_relation_results(self, relation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze relation validation results."""
        if not relation_results:
            return {}
        
        scores = [r['overall_score'] for r in relation_results if r['overall_score'] > 0]
        relation_types = Counter(r['item_data'].get('relation', 'UNKNOWN') for r in relation_results)
        
        return {
            'total_validated': len(relation_results),
            'average_score': sum(scores) / len(scores) if scores else 0,
            'score_distribution': {
                'excellent': len([s for s in scores if s >= 4.5]),
                'good': len([s for s in scores if 3.5 <= s < 4.5]),
                'average': len([s for s in scores if 2.5 <= s < 3.5]),
                'below_average': len([s for s in scores if 1.5 <= s < 2.5]),
                'poor': len([s for s in scores if s < 1.5])
            },
            'relation_type_performance': dict(relation_types),
            'common_issues': self._get_common_issues(relation_results)
        }
    
    def _get_common_issues(self, results: List[Dict[str, Any]]) -> List[str]:
        """Get common issues from validation results."""
        all_issues = []
        for result in results:
            all_issues.extend(result.get('issues', []))
        
        issue_counts = Counter(all_issues)
        return [issue for issue, count in issue_counts.most_common(5)]
    
    def _generate_recommendations(self, results: Dict[str, Any]) -> List[str]:
        """Generate overall recommendations based on validation results."""
        recommendations = []
        
        # Get graph validation recommendations
        graph_recs = results.get('graph_validation', {}).get('recommendations', [])
        recommendations.extend(graph_recs)
        
        # Add performance-based recommendations
        entity_analysis = results.get('entity_analysis', {})
        relation_analysis = results.get('relation_analysis', {})
        
        if entity_analysis.get('average_score', 0) < 3.0:
            recommendations.append("Improve entity extraction patterns and validation")
        
        if relation_analysis.get('average_score', 0) < 3.0:
            recommendations.append("Enhance relation extraction patterns and validation")
        
        return list(set(recommendations))  # Remove duplicates

def main():
    """Test the LLM-as-a-Judge validator."""
    print("🧪 Testing DocRED LLM-as-a-Judge Validator")
    print("=" * 60)
    
    # Initialize validator
    validator = DocREDLLMJudgeValidator()
    
    # Run validation
    results = validator.run_validation("ie_results.json", "general_ontology.json")
    
    # Save results
    output_paths = {
        'validation_results': 'llm_judge_validation_results.json',
        'detailed_analysis': 'llm_judge_detailed_analysis.json',
        'validation_statistics': 'llm_judge_statistics.json'
    }
    
    validator.save_results(results, output_paths)
    
    print("\n✅ LLM-as-a-Judge validation completed!")

if __name__ == "__main__":
    main()
