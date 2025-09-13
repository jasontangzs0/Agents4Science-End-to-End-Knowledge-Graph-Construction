"""
LLM-as-a-Judge Knowledge Graph Validation System
Stage 5: Benchmarking Framework - LLM-as-a-Judge Validation
"""

import json
import random
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict, Counter
import statistics

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openrouter_llm_interaction import OpenRouterLLM
from llm_judge_config import (
    LLM_CONFIG, SAMPLING_CONFIG, VALIDATION_CRITERIA, 
    VALIDATION_PROMPTS, QUALITY_METRICS, PROCESSING_CONFIG, ERROR_HANDLING
)


@dataclass
class ValidationResult:
    """Result of a single validation"""
    item_id: str
    item_type: str  # 'node' or 'edge'
    scores: Dict[str, float]
    overall_score: float
    reasoning: str
    issues: List[str]
    timestamp: str


@dataclass
class GraphValidationResult:
    """Result of graph-level validation"""
    scores: Dict[str, float]
    overall_score: float
    reasoning: str
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]
    timestamp: str


class LLMJudgeValidator:
    """
    LLM-as-a-Judge system for validating knowledge graph quality
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the LLM-as-a-Judge validator
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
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
    
    def load_knowledge_graph(self, kg_path: str) -> Dict[str, Any]:
        """
        Load the knowledge graph from JSON file
        
        Args:
            kg_path: Path to the knowledge graph JSON file
            
        Returns:
            Dictionary containing the knowledge graph data
        """
        try:
            with open(kg_path, 'r', encoding='utf-8') as f:
                kg_data = json.load(f)
            
            print(f"✓ Loaded knowledge graph with {len(kg_data.get('nodes', []))} nodes and {len(kg_data.get('edges', []))} edges")
            return kg_data
            
        except Exception as e:
            print(f"✗ Error loading knowledge graph: {e}")
            raise
    
    def load_ontology(self, ontology_path: str) -> Dict[str, Any]:
        """
        Load the ontology from JSON file
        
        Args:
            ontology_path: Path to the ontology JSON file
            
        Returns:
            Dictionary containing the ontology data
        """
        try:
            with open(ontology_path, 'r', encoding='utf-8') as f:
                ontology = json.load(f)
            
            print(f"✓ Loaded ontology with {len(ontology.get('concept_types', []))} concept types and {len(ontology.get('relation_types', []))} relation types")
            return ontology
            
        except Exception as e:
            print(f"✗ Error loading ontology: {e}")
            raise
    
    def sample_nodes(self, nodes: List[Dict[str, Any]], sampling_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Sample nodes for validation using stratified sampling
        
        Args:
            nodes: List of all nodes
            sampling_config: Sampling configuration
            
        Returns:
            List of sampled nodes
        """
        sampled_nodes = []
        
        # Group nodes by entity type
        nodes_by_type = defaultdict(list)
        for node in nodes:
            entity_type = node.get('properties', {}).get('concept_type', 'UNKNOWN')
            nodes_by_type[entity_type].append(node)
        
        # Stratified sampling by entity type
        entity_type_sampling = sampling_config.get('entity_type_sampling', {})
        for entity_type, target_count in entity_type_sampling.items():
            if entity_type in nodes_by_type:
                available_nodes = nodes_by_type[entity_type]
                sample_size = min(target_count, len(available_nodes))
                sampled = random.sample(available_nodes, sample_size)
                sampled_nodes.extend(sampled)
        
        # Fill remaining slots with random sampling
        remaining_slots = sampling_config.get('node_samples', 50) - len(sampled_nodes)
        if remaining_slots > 0:
            remaining_nodes = [node for node in nodes if node not in sampled_nodes]
            if remaining_nodes:
                additional_samples = random.sample(remaining_nodes, min(remaining_slots, len(remaining_nodes)))
                sampled_nodes.extend(additional_samples)
        
        print(f"✓ Sampled {len(sampled_nodes)} nodes for validation")
        return sampled_nodes
    
    def sample_edges(self, edges: List[Dict[str, Any]], sampling_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Sample edges for validation using stratified sampling
        
        Args:
            edges: List of all edges
            sampling_config: Sampling configuration
            
        Returns:
            List of sampled edges
        """
        sampled_edges = []
        
        # Group edges by relation type
        edges_by_type = defaultdict(list)
        for edge in edges:
            relation_type = edge.get('properties', {}).get('relation_type', 'UNKNOWN')
            edges_by_type[relation_type].append(edge)
        
        # Stratified sampling by relation type
        relation_type_sampling = sampling_config.get('relation_type_sampling', {})
        for relation_type, target_count in relation_type_sampling.items():
            if relation_type in edges_by_type:
                available_edges = edges_by_type[relation_type]
                sample_size = min(target_count, len(available_edges))
                sampled = random.sample(available_edges, sample_size)
                sampled_edges.extend(sampled)
        
        # Fill remaining slots with random sampling
        remaining_slots = sampling_config.get('edge_samples', 50) - len(sampled_edges)
        if remaining_slots > 0:
            remaining_edges = [edge for edge in edges if edge not in sampled_edges]
            if remaining_edges:
                additional_samples = random.sample(remaining_edges, min(remaining_slots, len(remaining_edges)))
                sampled_edges.extend(additional_samples)
        
        print(f"✓ Sampled {len(sampled_edges)} edges for validation")
        return sampled_edges
    
    def validate_node(self, node: Dict[str, Any], context: str = "") -> ValidationResult:
        """
        Validate a single node using LLM-as-a-Judge
        
        Args:
            node: Node data
            context: Additional context for validation
            
        Returns:
            ValidationResult object
        """
        try:
            # Extract node information
            node_id = node.get('id', 'unknown')
            label = node.get('label', '')
            properties = node.get('properties', {})
            entity_type = properties.get('concept_type', 'UNKNOWN')
            confidence = properties.get('confidence', 0.0)
            
            # Prepare validation prompt
            prompt = VALIDATION_PROMPTS['node_validation'].format(
                label=label,
                entity_type=entity_type,
                confidence=confidence,
                context=context
            )
            
            # Get LLM validation
            response = self.llm.simple_chat(
                prompt,
                "You are an expert knowledge graph validator. Provide detailed, objective evaluations."
            )
            
            # Parse LLM response
            validation_data = self._parse_validation_response(response)
            
            # Create validation result
            result = ValidationResult(
                item_id=node_id,
                item_type='node',
                scores=validation_data.get('scores', {}),
                overall_score=validation_data.get('overall_score', 0.0),
                reasoning=validation_data.get('reasoning', ''),
                issues=validation_data.get('issues', []),
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
            
            self.stats["successful_validations"] += 1
            return result
            
        except Exception as e:
            print(f"✗ Error validating node {node.get('id', 'unknown')}: {e}")
            self.stats["failed_validations"] += 1
            
            # Return default validation result
            return ValidationResult(
                item_id=node.get('id', 'unknown'),
                item_type='node',
                scores={},
                overall_score=0.0,
                reasoning=f"Validation failed: {str(e)}",
                issues=[f"Validation error: {str(e)}"],
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
    
    def validate_edge(self, edge: Dict[str, Any], nodes: Dict[str, Any], context: str = "") -> ValidationResult:
        """
        Validate a single edge using LLM-as-a-Judge
        
        Args:
            edge: Edge data
            nodes: Dictionary of nodes for context
            context: Additional context for validation
            
        Returns:
            ValidationResult object
        """
        try:
            # Extract edge information
            edge_id = edge.get('id', 'unknown')
            source = edge.get('source', '')
            target = edge.get('target', '')
            properties = edge.get('properties', {})
            relation_type = properties.get('relation_type', 'UNKNOWN')
            confidence = properties.get('confidence', 0.0)
            
            # Get subject and object information
            subject_node = nodes.get(source, {})
            object_node = nodes.get(target, {})
            
            subject_label = subject_node.get('label', source)
            object_label = object_node.get('label', target)
            subject_type = subject_node.get('properties', {}).get('concept_type', 'UNKNOWN')
            object_type = object_node.get('properties', {}).get('concept_type', 'UNKNOWN')
            
            # Prepare validation prompt
            prompt = VALIDATION_PROMPTS['edge_validation'].format(
                subject_label=subject_label,
                subject_type=subject_type,
                object_label=object_label,
                object_type=object_type,
                relation_type=relation_type,
                confidence=confidence,
                context=context
            )
            
            # Get LLM validation
            response = self.llm.simple_chat(
                prompt,
                "You are an expert knowledge graph validator. Provide detailed, objective evaluations."
            )
            
            # Parse LLM response
            validation_data = self._parse_validation_response(response)
            
            # Create validation result
            result = ValidationResult(
                item_id=edge_id,
                item_type='edge',
                scores=validation_data.get('scores', {}),
                overall_score=validation_data.get('overall_score', 0.0),
                reasoning=validation_data.get('reasoning', ''),
                issues=validation_data.get('issues', []),
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
            
            self.stats["successful_validations"] += 1
            return result
            
        except Exception as e:
            print(f"✗ Error validating edge {edge.get('id', 'unknown')}: {e}")
            self.stats["failed_validations"] += 1
            
            # Return default validation result
            return ValidationResult(
                item_id=edge.get('id', 'unknown'),
                item_type='edge',
                scores={},
                overall_score=0.0,
                reasoning=f"Validation failed: {str(e)}",
                issues=[f"Validation error: {str(e)}"],
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
    
    def validate_graph(self, kg_data: Dict[str, Any], ontology: Dict[str, Any]) -> GraphValidationResult:
        """
        Validate the overall knowledge graph using LLM-as-a-Judge
        
        Args:
            kg_data: Knowledge graph data
            ontology: Ontology data
            
        Returns:
            GraphValidationResult object
        """
        try:
            # Extract graph statistics
            nodes = kg_data.get('nodes', [])
            edges = kg_data.get('edges', [])
            
            # Calculate basic statistics
            total_nodes = len(nodes)
            total_edges = len(edges)
            density = (2 * total_edges) / (total_nodes * (total_nodes - 1)) if total_nodes > 1 else 0
            
            # Count entity types
            entity_type_counts = Counter()
            for node in nodes:
                entity_type = node.get('properties', {}).get('concept_type', 'UNKNOWN')
                entity_type_counts[entity_type] += 1
            
            # Count relation types
            relation_type_counts = Counter()
            for edge in edges:
                relation_type = edge.get('properties', {}).get('relation_type', 'UNKNOWN')
                relation_type_counts[relation_type] += 1
            
            # Prepare validation prompt
            prompt = VALIDATION_PROMPTS['graph_validation'].format(
                total_nodes=total_nodes,
                total_edges=total_edges,
                density=density,
                components="Unknown",  # Would need to calculate this
                entity_distribution=dict(entity_type_counts),
                relation_distribution=dict(relation_type_counts)
            )
            
            # Get LLM validation
            response = self.llm.simple_chat(
                prompt,
                "You are an expert knowledge graph validator. Provide comprehensive, objective evaluations."
            )
            
            # Parse LLM response
            validation_data = self._parse_validation_response(response)
            
            # Create graph validation result
            result = GraphValidationResult(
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
            print(f"✗ Error validating graph: {e}")
            
            # Return default graph validation result
            return GraphValidationResult(
                scores={},
                overall_score=0.0,
                reasoning=f"Graph validation failed: {str(e)}",
                strengths=[],
                weaknesses=[f"Validation error: {str(e)}"],
                recommendations=["Fix validation system errors"],
                timestamp=time.strftime('%Y-%m-%d %H:%M:%S')
            )
    
    def _parse_validation_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM validation response
        
        Args:
            response: LLM response string
            
        Returns:
            Parsed validation data
        """
        try:
            # Try to extract JSON from response
            if '{' in response and '}' in response:
                start = response.find('{')
                end = response.rfind('}') + 1
                json_str = response[start:end]
                return json.loads(json_str)
            else:
                # Fallback: return default structure
                return {
                    "scores": {},
                    "overall_score": 0.0,
                    "reasoning": "Could not parse LLM response",
                    "issues": ["Response parsing failed"]
                }
                
        except json.JSONDecodeError as e:
            print(f"✗ Error parsing LLM response: {e}")
            return {
                "scores": {},
                "overall_score": 0.0,
                "reasoning": f"JSON parsing error: {str(e)}",
                "issues": ["Response parsing failed"]
            }
    
    def run_validation(self, kg_path: str, ontology_path: str) -> Dict[str, Any]:
        """
        Run complete LLM-as-a-Judge validation
        
        Args:
            kg_path: Path to knowledge graph JSON file
            ontology_path: Path to ontology JSON file
            
        Returns:
            Dictionary containing validation results
        """
        start_time = time.time()
        
        print("🕸️ Starting LLM-as-a-Judge Validation...")
        print("=" * 50)
        
        # Load data
        kg_data = self.load_knowledge_graph(kg_path)
        ontology = self.load_ontology(ontology_path)
        
        # Sample items for validation
        nodes = kg_data.get('nodes', [])
        edges = kg_data.get('edges', [])
        
        sampled_nodes = self.sample_nodes(nodes, SAMPLING_CONFIG)
        sampled_edges = self.sample_edges(edges, SAMPLING_CONFIG)
        
        # Create node lookup for edge validation
        node_lookup = {node['id']: node for node in nodes}
        
        # Validate nodes
        print(f"\n🔍 Validating {len(sampled_nodes)} nodes...")
        node_results = []
        for i, node in enumerate(sampled_nodes):
            print(f"  [{i+1}/{len(sampled_nodes)}] Validating node: {node.get('label', 'Unknown')} ({node.get('properties', {}).get('concept_type', 'Unknown')})")
            
            result = self.validate_node(node)
            node_results.append(result)
            self.validation_results.append(result)
            
            print(f"    ✓ Score: {result.overall_score:.2f} | Issues: {len(result.issues)}")
            
            # Add delay to avoid rate limiting
            time.sleep(0.5)
        
        # Validate edges
        print(f"\n🔗 Validating {len(sampled_edges)} edges...")
        edge_results = []
        for i, edge in enumerate(sampled_edges):
            source_label = node_lookup.get(edge.get('source', ''), {}).get('label', edge.get('source', 'Unknown'))
            target_label = node_lookup.get(edge.get('target', ''), {}).get('label', edge.get('target', 'Unknown'))
            relation_type = edge.get('properties', {}).get('relation_type', 'Unknown')
            
            print(f"  [{i+1}/{len(sampled_edges)}] Validating edge: {source_label} --[{relation_type}]--> {target_label}")
            
            result = self.validate_edge(edge, node_lookup)
            edge_results.append(result)
            self.validation_results.append(result)
            
            print(f"    ✓ Score: {result.overall_score:.2f} | Issues: {len(result.issues)}")
            
            # Add delay to avoid rate limiting
            time.sleep(0.5)
        
        # Validate overall graph
        print(f"\n📊 Validating overall graph...")
        graph_result = self.validate_graph(kg_data, ontology)
        self.graph_validation_result = graph_result
        
        # Calculate final statistics
        self.stats["total_validations"] = len(self.validation_results)
        self.stats["validation_time"] = time.time() - start_time
        
        # Calculate average scores
        if node_results:
            node_scores = [r.overall_score for r in node_results if r.overall_score > 0]
            self.stats["average_scores"]["nodes"] = statistics.mean(node_scores) if node_scores else 0.0
        
        if edge_results:
            edge_scores = [r.overall_score for r in edge_results if r.overall_score > 0]
            self.stats["average_scores"]["edges"] = statistics.mean(edge_scores) if edge_scores else 0.0
        
        if graph_result:
            self.stats["average_scores"]["graph"] = graph_result.overall_score
        
        # Prepare results
        results = {
            "validation_summary": {
                "total_validations": self.stats["total_validations"],
                "successful_validations": self.stats["successful_validations"],
                "failed_validations": self.stats["failed_validations"],
                "validation_time": self.stats["validation_time"],
                "average_scores": self.stats["average_scores"]
            },
            "node_validation": {
                "total_nodes_validated": len(node_results),
                "average_node_score": self.stats["average_scores"].get("nodes", 0.0),
                "node_results": [self._result_to_dict(r) for r in node_results]
            },
            "edge_validation": {
                "total_edges_validated": len(edge_results),
                "average_edge_score": self.stats["average_scores"].get("edges", 0.0),
                "edge_results": [self._result_to_dict(r) for r in edge_results]
            },
            "graph_validation": {
                "overall_score": graph_result.overall_score if graph_result else 0.0,
                "scores": graph_result.scores if graph_result else {},
                "reasoning": graph_result.reasoning if graph_result else "",
                "strengths": graph_result.strengths if graph_result else [],
                "weaknesses": graph_result.weaknesses if graph_result else [],
                "recommendations": graph_result.recommendations if graph_result else []
            }
        }
        
        print(f"\n✅ LLM-as-a-Judge validation completed in {self.stats['validation_time']:.2f} seconds")
        return results
    
    def _result_to_dict(self, result: ValidationResult) -> Dict[str, Any]:
        """Convert ValidationResult to dictionary"""
        return {
            "item_id": result.item_id,
            "item_type": result.item_type,
            "scores": result.scores,
            "overall_score": result.overall_score,
            "reasoning": result.reasoning,
            "issues": result.issues,
            "timestamp": result.timestamp
        }
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        """
        Save validation results to file
        
        Args:
            results: Validation results
            output_path: Output file path
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"✓ Validation results saved to {output_path}")
        except Exception as e:
            print(f"✗ Error saving results: {e}")


def main():
    """Example usage of the LLM-as-a-Judge validator"""
    validator = LLMJudgeValidator()
    
    # Run validation
    results = validator.run_validation(
        kg_path="../knowledge_graph_assembly/knowledge_graph.json",
        ontology_path="../financial_ontology.json"
    )
    
    # Save results
    validator.save_results(results, "./llm_judge_validation_results.json")
    
    # Print summary
    print("\n📋 Validation Summary:")
    print(f"Total validations: {results['validation_summary']['total_validations']}")
    print(f"Success rate: {results['validation_summary']['successful_validations'] / results['validation_summary']['total_validations'] * 100:.1f}%")
    print(f"Average node score: {results['validation_summary']['average_scores'].get('nodes', 0.0):.2f}")
    print(f"Average edge score: {results['validation_summary']['average_scores'].get('edges', 0.0):.2f}")
    print(f"Overall graph score: {results['validation_summary']['average_scores'].get('graph', 0.0):.2f}")


if __name__ == "__main__":
    main()
