#!/usr/bin/env python3
"""
LLM-as-a-Judge Validator for CDR Dataset.
Validates the quality of CDR knowledge graph using LLM-based assessment.
"""

import json
import os
import sys
import time
import random
from typing import Dict, List, Set, Any, Tuple
from collections import defaultdict, Counter

# Add parent directory to path to import LLM client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrouter_llm_interaction import OpenRouterLLM
from llm_judge_config import get_config

class CDRLLMJudgeValidator:
    """
    Validates CDR knowledge graph using LLM-as-a-Judge approach.
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize the LLM-as-a-Judge validator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config()
        self.llm = OpenRouterLLM()
        self.knowledge_graph = None
        self.ontology = None
        self.validation_results = []
        
    def load_knowledge_graph(self, kg_file: str = None) -> Dict:
        """
        Load the knowledge graph from file.
        
        Args:
            kg_file: Path to knowledge graph file
            
        Returns:
            Knowledge graph data
        """
        kg_file = kg_file or self.config['input_output']['knowledge_graph_file']
        
        try:
            print(f"📚 Loading knowledge graph from {kg_file}...")
            
            with open(kg_file, 'r', encoding='utf-8') as f:
                self.knowledge_graph = json.load(f)
            
            print(f"✓ Loaded knowledge graph:")
            print(f"   Nodes: {self.knowledge_graph['metadata']['nodes']}")
            print(f"   Edges: {self.knowledge_graph['metadata']['edges']}")
            
            return self.knowledge_graph
            
        except Exception as e:
            print(f"✗ Error loading knowledge graph: {e}")
            return None
    
    def load_ontology(self, ontology_file: str = None) -> Dict:
        """
        Load the ontology from file.
        
        Args:
            ontology_file: Path to ontology file
            
        Returns:
            Ontology data
        """
        ontology_file = ontology_file or self.config['input_output']['ontology_file']
        
        try:
            print(f"📚 Loading ontology from {ontology_file}...")
            
            with open(ontology_file, 'r', encoding='utf-8') as f:
                self.ontology = json.load(f)
            
            print(f"✓ Loaded ontology:")
            print(f"   Concepts: {len(self.ontology.get('concepts', {}))}")
            print(f"   Relations: {len(self.ontology.get('relations', []))}")
            
            return self.ontology
            
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            return None
    
    def sample_entities(self, num_samples: int = None) -> List[Dict]:
        """
        Sample entities for validation.
        
        Args:
            num_samples: Number of entities to sample
            
        Returns:
            List of sampled entities
        """
        num_samples = num_samples or self.config['sampling']['entity_samples']
        
        if not self.knowledge_graph or 'nodes' not in self.knowledge_graph:
            print("✗ No knowledge graph loaded")
            return []
        
        nodes = self.knowledge_graph['nodes']
        
        # Filter by confidence threshold
        min_confidence = self.config['sampling']['min_confidence_threshold']
        filtered_nodes = [node for node in nodes if node.get('avg_confidence', 0) >= min_confidence]
        
        if len(filtered_nodes) < num_samples:
            print(f"⚠️  Only {len(filtered_nodes)} entities meet confidence threshold, sampling all")
            sampled_entities = filtered_nodes
        else:
            # Stratified sampling by entity type
            if self.config['sampling']['use_stratified_sampling']:
                sampled_entities = self._stratified_sample_entities(filtered_nodes, num_samples)
            else:
                sampled_entities = random.sample(filtered_nodes, num_samples)
        
        print(f"✓ Sampled {len(sampled_entities)} entities for validation")
        return sampled_entities
    
    def _stratified_sample_entities(self, nodes: List[Dict], num_samples: int) -> List[Dict]:
        """
        Perform stratified sampling by entity type.
        
        Args:
            nodes: List of all nodes
            num_samples: Number of samples to select
            
        Returns:
            List of sampled nodes
        """
        # Group nodes by type
        nodes_by_type = defaultdict(list)
        for node in nodes:
            entity_type = node.get('type', 'unknown')
            nodes_by_type[entity_type].append(node)
        
        # Calculate samples per type
        num_types = len(nodes_by_type)
        samples_per_type = num_samples // num_types
        remaining_samples = num_samples % num_types
        
        sampled_entities = []
        
        # Sample from each type
        for i, (entity_type, type_nodes) in enumerate(nodes_by_type.items()):
            type_samples = samples_per_type
            if i < remaining_samples:
                type_samples += 1
            
            if len(type_nodes) >= type_samples:
                sampled_entities.extend(random.sample(type_nodes, type_samples))
            else:
                sampled_entities.extend(type_nodes)
        
        return sampled_entities
    
    def sample_relations(self, num_samples: int = None) -> List[Dict]:
        """
        Sample relations for validation.
        
        Args:
            num_samples: Number of relations to sample
            
        Returns:
            List of sampled relations
        """
        num_samples = num_samples or self.config['sampling']['relation_samples']
        
        if not self.knowledge_graph or 'edges' not in self.knowledge_graph:
            print("✗ No knowledge graph loaded")
            return []
        
        edges = self.knowledge_graph['edges']
        
        # Filter by confidence threshold
        min_confidence = self.config['sampling']['min_confidence_threshold']
        filtered_edges = [edge for edge in edges if edge.get('confidence', 0) >= min_confidence]
        
        if len(filtered_edges) < num_samples:
            print(f"⚠️  Only {len(filtered_edges)} relations meet confidence threshold, sampling all")
            sampled_relations = filtered_edges
        else:
            # Stratified sampling by relation type
            if self.config['sampling']['use_stratified_sampling']:
                sampled_relations = self._stratified_sample_relations(filtered_edges, num_samples)
            else:
                sampled_relations = random.sample(filtered_edges, num_samples)
        
        print(f"✓ Sampled {len(sampled_relations)} relations for validation")
        return sampled_relations
    
    def _stratified_sample_relations(self, edges: List[Dict], num_samples: int) -> List[Dict]:
        """
        Perform stratified sampling by relation type.
        
        Args:
            edges: List of all edges
            num_samples: Number of samples to select
            
        Returns:
            List of sampled edges
        """
        # Group edges by type
        edges_by_type = defaultdict(list)
        for edge in edges:
            relation_type = edge.get('relation_type', 'unknown')
            edges_by_type[relation_type].append(edge)
        
        # Calculate samples per type
        num_types = len(edges_by_type)
        samples_per_type = num_samples // num_types
        remaining_samples = num_samples % num_types
        
        sampled_relations = []
        
        # Sample from each type
        for i, (relation_type, type_edges) in enumerate(edges_by_type.items()):
            type_samples = samples_per_type
            if i < remaining_samples:
                type_samples += 1
            
            if len(type_edges) >= type_samples:
                sampled_relations.extend(random.sample(type_edges, type_samples))
            else:
                sampled_relations.extend(type_edges)
        
        return sampled_relations
    
    def validate_entity(self, entity: Dict) -> Dict:
        """
        Validate a single entity using LLM.
        
        Args:
            entity: Entity to validate
            
        Returns:
            Validation result
        """
        # Prepare context (simplified for this example)
        context = f"Entity extracted from biomedical literature with confidence {entity.get('avg_confidence', 0):.2f}"
        
        # Create prompt
        prompt = self.config['prompts']['entity_validation'].format(
            entity_text=entity['id'],
            entity_type=entity.get('type', 'unknown'),
            context=context,
            confidence=entity.get('avg_confidence', 0)
        )
        
        try:
            response = self.llm.simple_chat(prompt)
            validation_result = self._parse_validation_response(response)
            validation_result['entity'] = entity
            validation_result['validation_type'] = 'entity'
            
            return validation_result
            
        except Exception as e:
            print(f"✗ Entity validation failed: {e}")
            return {
                'entity': entity,
                'validation_type': 'entity',
                'error': str(e),
                'scores': {},
                'overall_score': 0,
                'issues': ['Validation failed'],
                'recommendations': ['Retry validation'],
                'explanation': 'Validation failed due to error'
            }
    
    def validate_relation(self, relation: Dict) -> Dict:
        """
        Validate a single relation using LLM.
        
        Args:
            relation: Relation to validate
            
        Returns:
            Validation result
        """
        # Prepare context
        context = relation.get('context', 'Relation extracted from biomedical literature')
        
        # Create prompt
        prompt = self.config['prompts']['relation_validation'].format(
            head_entity=relation['source'],
            head_type='unknown',  # Could be enhanced to look up entity types
            tail_entity=relation['target'],
            tail_type='unknown',  # Could be enhanced to look up entity types
            relation_type=relation.get('relation_type', 'unknown'),
            context=context,
            confidence=relation.get('confidence', 0)
        )
        
        try:
            response = self.llm.simple_chat(prompt)
            validation_result = self._parse_validation_response(response)
            validation_result['relation'] = relation
            validation_result['validation_type'] = 'relation'
            
            return validation_result
            
        except Exception as e:
            print(f"✗ Relation validation failed: {e}")
            return {
                'relation': relation,
                'validation_type': 'relation',
                'error': str(e),
                'scores': {},
                'overall_score': 0,
                'issues': ['Validation failed'],
                'recommendations': ['Retry validation'],
                'explanation': 'Validation failed due to error'
            }
    
    def validate_graph(self) -> Dict:
        """
        Validate the entire knowledge graph using LLM.
        
        Returns:
            Graph validation result
        """
        if not self.knowledge_graph:
            return {'error': 'No knowledge graph loaded'}
        
        # Prepare graph statistics
        metadata = self.knowledge_graph['metadata']
        nodes = self.knowledge_graph['nodes']
        edges = self.knowledge_graph['edges']
        
        # Get entity types
        entity_types = list(metadata.get('entity_types', {}).keys())
        
        # Get relation types
        relation_types = list(metadata.get('relation_types', {}).keys())
        
        # Sample entities and relations for context
        sample_entities = random.sample(nodes, min(10, len(nodes)))
        sample_relations = random.sample(edges, min(10, len(edges)))
        
        # Create prompt
        prompt = self.config['prompts']['graph_validation'].format(
            num_nodes=metadata.get('nodes', 0),
            num_edges=metadata.get('edges', 0),
            entity_types=', '.join(entity_types),
            relation_types=', '.join(relation_types),
            sample_entities=str(sample_entities[:5]),
            sample_relations=str(sample_relations[:5])
        )
        
        try:
            response = self.llm.simple_chat(prompt)
            validation_result = self._parse_validation_response(response)
            validation_result['validation_type'] = 'graph'
            validation_result['graph_metadata'] = metadata
            
            return validation_result
            
        except Exception as e:
            print(f"✗ Graph validation failed: {e}")
            return {
                'validation_type': 'graph',
                'error': str(e),
                'scores': {},
                'overall_score': 0,
                'issues': ['Validation failed'],
                'recommendations': ['Retry validation'],
                'explanation': 'Validation failed due to error'
            }
    
    def _parse_validation_response(self, response: str) -> Dict:
        """
        Parse LLM validation response.
        
        Args:
            response: LLM response string
            
        Returns:
            Parsed validation result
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
            result = json.loads(json_str)
            
            # Ensure required fields exist
            if 'scores' not in result:
                result['scores'] = {}
            if 'overall_score' not in result:
                result['overall_score'] = 0
            if 'issues' not in result:
                result['issues'] = []
            if 'recommendations' not in result:
                result['recommendations'] = []
            if 'explanation' not in result:
                result['explanation'] = 'No explanation provided'
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"✗ JSON parsing failed: {e}")
            return {
                'scores': {},
                'overall_score': 0,
                'issues': ['Response parsing failed'],
                'recommendations': ['Improve response format'],
                'explanation': 'Failed to parse LLM response'
            }
    
    def run_validation(self):
        """
        Run the complete LLM-as-a-Judge validation process.
        """
        print("🧠 CDR LLM-as-a-Judge Validation")
        print("=" * 50)
        
        start_time = time.time()
        
        # Load knowledge graph and ontology
        if not self.load_knowledge_graph():
            print("✗ Failed to load knowledge graph. Exiting.")
            return
        
        if not self.load_ontology():
            print("⚠️  Failed to load ontology. Continuing without ontology context.")
        
        # Sample entities and relations
        entities = self.sample_entities()
        relations = self.sample_relations()
        
        # Validate entities
        print(f"\n🔍 Validating {len(entities)} entities...")
        for i, entity in enumerate(entities):
            if i % 5 == 0:
                print(f"   Validating entity {i+1}/{len(entities)}")
            
            validation_result = self.validate_entity(entity)
            self.validation_results.append(validation_result)
        
        # Validate relations
        print(f"\n🔗 Validating {len(relations)} relations...")
        for i, relation in enumerate(relations):
            if i % 5 == 0:
                print(f"   Validating relation {i+1}/{len(relations)}")
            
            validation_result = self.validate_relation(relation)
            self.validation_results.append(validation_result)
        
        # Validate graph
        print(f"\n📊 Validating knowledge graph...")
        graph_validation = self.validate_graph()
        self.validation_results.append(graph_validation)
        
        end_time = time.time()
        
        # Save results
        self.save_results()
        
        # Print summary
        self.print_validation_summary(end_time - start_time)
    
    def save_results(self):
        """
        Save validation results to files.
        """
        print(f"\n💾 Saving validation results...")
        
        # Save raw results
        results_file = self.config['input_output']['validation_results_file']
        try:
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(self.validation_results, f, indent=2, ensure_ascii=False)
            print(f"✓ Validation results saved to {results_file}")
        except Exception as e:
            print(f"✗ Error saving validation results: {e}")
        
        # Generate and save detailed analysis
        analysis = self.generate_detailed_analysis()
        analysis_file = self.config['input_output']['detailed_analysis_file']
        try:
            with open(analysis_file, 'w', encoding='utf-8') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print(f"✓ Detailed analysis saved to {analysis_file}")
        except Exception as e:
            print(f"✗ Error saving detailed analysis: {e}")
        
        # Generate and save statistics
        statistics = self.generate_statistics()
        stats_file = self.config['input_output']['statistics_file']
        try:
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(statistics, f, indent=2, ensure_ascii=False)
            print(f"✓ Statistics saved to {stats_file}")
        except Exception as e:
            print(f"✗ Error saving statistics: {e}")
    
    def generate_detailed_analysis(self) -> Dict:
        """
        Generate detailed analysis of validation results.
        
        Returns:
            Detailed analysis dictionary
        """
        analysis = {
            'summary': {},
            'entity_analysis': {},
            'relation_analysis': {},
            'graph_analysis': {},
            'common_issues': [],
            'recommendations': []
        }
        
        # Separate results by type
        entity_results = [r for r in self.validation_results if r.get('validation_type') == 'entity']
        relation_results = [r for r in self.validation_results if r.get('validation_type') == 'relation']
        graph_results = [r for r in self.validation_results if r.get('validation_type') == 'graph']
        
        # Overall summary
        analysis['summary'] = {
            'total_validations': len(self.validation_results),
            'entity_validations': len(entity_results),
            'relation_validations': len(relation_results),
            'graph_validations': len(graph_results),
            'successful_validations': len([r for r in self.validation_results if 'error' not in r]),
            'failed_validations': len([r for r in self.validation_results if 'error' in r])
        }
        
        # Entity analysis
        if entity_results:
            entity_scores = [r.get('overall_score', 0) for r in entity_results if 'overall_score' in r]
            analysis['entity_analysis'] = {
                'count': len(entity_results),
                'avg_score': sum(entity_scores) / len(entity_scores) if entity_scores else 0,
                'min_score': min(entity_scores) if entity_scores else 0,
                'max_score': max(entity_scores) if entity_scores else 0,
                'score_distribution': self._get_score_distribution(entity_scores)
            }
        
        # Relation analysis
        if relation_results:
            relation_scores = [r.get('overall_score', 0) for r in relation_results if 'overall_score' in r]
            analysis['relation_analysis'] = {
                'count': len(relation_results),
                'avg_score': sum(relation_scores) / len(relation_scores) if relation_scores else 0,
                'min_score': min(relation_scores) if relation_scores else 0,
                'max_score': max(relation_scores) if relation_scores else 0,
                'score_distribution': self._get_score_distribution(relation_scores)
            }
        
        # Graph analysis
        if graph_results:
            graph_result = graph_results[0]
            analysis['graph_analysis'] = {
                'overall_score': graph_result.get('overall_score', 0),
                'scores': graph_result.get('scores', {}),
                'issues': graph_result.get('issues', []),
                'recommendations': graph_result.get('recommendations', [])
            }
        
        # Common issues and recommendations
        all_issues = []
        all_recommendations = []
        
        for result in self.validation_results:
            all_issues.extend(result.get('issues', []))
            all_recommendations.extend(result.get('recommendations', []))
        
        analysis['common_issues'] = self._get_common_items(all_issues)
        analysis['recommendations'] = self._get_common_items(all_recommendations)
        
        return analysis
    
    def _get_score_distribution(self, scores: List[float]) -> Dict[str, int]:
        """Get score distribution."""
        distribution = {
            'excellent (4.5-5.0)': 0,
            'good (3.5-4.5)': 0,
            'average (2.5-3.5)': 0,
            'below_average (1.5-2.5)': 0,
            'poor (1.0-1.5)': 0
        }
        
        for score in scores:
            if score >= 4.5:
                distribution['excellent (4.5-5.0)'] += 1
            elif score >= 3.5:
                distribution['good (3.5-4.5)'] += 1
            elif score >= 2.5:
                distribution['average (2.5-3.5)'] += 1
            elif score >= 1.5:
                distribution['below_average (1.5-2.5)'] += 1
            else:
                distribution['poor (1.0-1.5)'] += 1
        
        return distribution
    
    def _get_common_items(self, items: List[str], top_n: int = 10) -> List[Tuple[str, int]]:
        """Get most common items."""
        counter = Counter(items)
        return counter.most_common(top_n)
    
    def generate_statistics(self) -> Dict:
        """
        Generate validation statistics.
        
        Returns:
            Statistics dictionary
        """
        stats = {
            'validation_summary': {},
            'score_statistics': {},
            'quality_metrics': {}
        }
        
        # Validation summary
        successful_validations = [r for r in self.validation_results if 'error' not in r]
        failed_validations = [r for r in self.validation_results if 'error' in r]
        
        stats['validation_summary'] = {
            'total_validations': len(self.validation_results),
            'successful_validations': len(successful_validations),
            'failed_validations': len(failed_validations),
            'success_rate': len(successful_validations) / len(self.validation_results) if self.validation_results else 0
        }
        
        # Score statistics
        all_scores = [r.get('overall_score', 0) for r in successful_validations if 'overall_score' in r]
        
        if all_scores:
            stats['score_statistics'] = {
                'count': len(all_scores),
                'mean': sum(all_scores) / len(all_scores),
                'median': sorted(all_scores)[len(all_scores) // 2],
                'min': min(all_scores),
                'max': max(all_scores),
                'std_dev': self._calculate_std_dev(all_scores)
            }
        
        # Quality metrics
        entity_results = [r for r in successful_validations if r.get('validation_type') == 'entity']
        relation_results = [r for r in successful_validations if r.get('validation_type') == 'relation']
        graph_results = [r for r in successful_validations if r.get('validation_type') == 'graph']
        
        stats['quality_metrics'] = {
            'entity_quality': {
                'count': len(entity_results),
                'avg_score': sum(r.get('overall_score', 0) for r in entity_results) / len(entity_results) if entity_results else 0
            },
            'relation_quality': {
                'count': len(relation_results),
                'avg_score': sum(r.get('overall_score', 0) for r in relation_results) / len(relation_results) if relation_results else 0
            },
            'graph_quality': {
                'count': len(graph_results),
                'avg_score': sum(r.get('overall_score', 0) for r in graph_results) / len(graph_results) if graph_results else 0
            }
        }
        
        return stats
    
    def _calculate_std_dev(self, scores: List[float]) -> float:
        """Calculate standard deviation."""
        if len(scores) < 2:
            return 0
        
        mean = sum(scores) / len(scores)
        variance = sum((score - mean) ** 2 for score in scores) / (len(scores) - 1)
        return variance ** 0.5
    
    def print_validation_summary(self, processing_time: float):
        """
        Print validation summary.
        
        Args:
            processing_time: Total processing time in seconds
        """
        print("\n" + "=" * 50)
        print("📊 LLM-AS-A-JUDGE VALIDATION SUMMARY")
        print("=" * 50)
        
        successful_validations = [r for r in self.validation_results if 'error' not in r]
        failed_validations = [r for r in self.validation_results if 'error' in r]
        
        print(f"⏱️  Total processing time: {processing_time:.2f} seconds")
        print(f"🔍 Total validations: {len(self.validation_results)}")
        print(f"✅ Successful validations: {len(successful_validations)}")
        print(f"❌ Failed validations: {len(failed_validations)}")
        print(f"📈 Success rate: {len(successful_validations) / len(self.validation_results) * 100:.1f}%")
        
        if successful_validations:
            all_scores = [r.get('overall_score', 0) for r in successful_validations if 'overall_score' in r]
            if all_scores:
                print(f"📊 Overall quality score: {sum(all_scores) / len(all_scores):.2f}/5.0")
        
        # Breakdown by type
        entity_results = [r for r in successful_validations if r.get('validation_type') == 'entity']
        relation_results = [r for r in successful_validations if r.get('validation_type') == 'relation']
        graph_results = [r for r in successful_validations if r.get('validation_type') == 'graph']
        
        print(f"\n📋 Validation Breakdown:")
        print(f"   • Entity validations: {len(entity_results)}")
        print(f"   • Relation validations: {len(relation_results)}")
        print(f"   • Graph validations: {len(graph_results)}")
        
        if entity_results:
            entity_scores = [r.get('overall_score', 0) for r in entity_results if 'overall_score' in r]
            if entity_scores:
                print(f"   • Entity quality: {sum(entity_scores) / len(entity_scores):.2f}/5.0")
        
        if relation_results:
            relation_scores = [r.get('overall_score', 0) for r in relation_results if 'overall_score' in r]
            if relation_scores:
                print(f"   • Relation quality: {sum(relation_scores) / len(relation_scores):.2f}/5.0")
        
        if graph_results:
            graph_score = graph_results[0].get('overall_score', 0)
            print(f"   • Graph quality: {graph_score:.2f}/5.0")
        
        print(f"\n📁 Results saved to:")
        print(f"   • {self.config['input_output']['validation_results_file']}")
        print(f"   • {self.config['input_output']['detailed_analysis_file']}")
        print(f"   • {self.config['input_output']['statistics_file']}")
        
        print("\n✅ LLM-as-a-Judge validation completed!")

def main():
    """Main function to run LLM-as-a-Judge validation."""
    # Initialize validator
    validator = CDRLLMJudgeValidator()
    
    # Run validation
    validator.run_validation()

if __name__ == "__main__":
    main()
