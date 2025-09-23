"""
Ensemble scoring and candidate combination generation
"""

import itertools
from typing import Dict, Any, List, Tuple
import numpy as np


def ensemble_number_scores(ml_white: Dict[int, float], ml_bonus: Dict[int, float], 
                          sim_white: Dict[int, float], sim_bonus: Dict[int, float], 
                          config: Dict[str, Any]) -> Dict[str, Dict[int, float]]:
    """
    Calculate ensemble scores by combining ML-lite and simulation scores.
    
    Args:
        ml_white: ML-lite scores for white numbers
        ml_bonus: ML-lite scores for bonus numbers
        sim_white: Simulation normalized scores for white numbers
        sim_bonus: Simulation normalized scores for bonus numbers
        config: Configuration with ensemble.alpha
        
    Returns:
        Dictionary with ensemble scores for white and bonus numbers
    """
    alpha = config['ensemble']['alpha']
    
    # Calculate ensemble scores: α * ml + (1-α) * sim
    white_ensemble = {}
    for num in ml_white.keys():
        ml_score = ml_white[num]
        sim_score = sim_white.get(num, 0.0)  # Default to 0 if not in simulation
        white_ensemble[num] = alpha * ml_score + (1 - alpha) * sim_score
    
    bonus_ensemble = {}
    for num in ml_bonus.keys():
        ml_score = ml_bonus[num]
        sim_score = sim_bonus.get(num, 0.0)  # Default to 0 if not in simulation
        bonus_ensemble[num] = alpha * ml_score + (1 - alpha) * sim_score
    
    return {
        "white": white_ensemble,
        "bonus": bonus_ensemble
    }


def generate_candidate_combos(ens_white: Dict[int, float], ens_bonus: Dict[int, float], 
                             config: Dict[str, Any], game_rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate candidate combinations from top ensemble-scored numbers.
    
    Args:
        ens_white: Ensemble scores for white numbers
        ens_bonus: Ensemble scores for bonus numbers
        config: Configuration with candidate parameters
        game_rules: Game rules for number ranges
        
    Returns:
        List of top candidate combinations with scores
    """
    top_white = config['candidate']['top_white']
    top_bonus = config['candidate']['top_bonus']
    topN = config['candidate']['topN']
    
    # Get current rule for number ranges
    current_rule = game_rules[-1]  # Latest rule
    white_max = current_rule['white_max']
    bonus_max = current_rule['bonus_max']
    
    # Select top white numbers
    sorted_white = sorted(ens_white.items(), key=lambda x: x[1], reverse=True)
    top_white_numbers = [num for num, score in sorted_white[:top_white]]
    
    # Select top bonus numbers with diversity option
    sorted_bonus = sorted(ens_bonus.items(), key=lambda x: x[1], reverse=True)
    
    # Check if bonus diversity is enabled
    diversity_config = config.get('candidate', {}).get('bonus_diversity', {})
    if diversity_config.get('enabled', False):
        top_k = diversity_config.get('top_k', 5)
        temperature = diversity_config.get('temperature', 1.5)
        bonus_weight = diversity_config.get('bonus_weight', 0.7)
        
        # Get top-k bonus candidates
        top_bonus_candidates = sorted_bonus[:min(top_k, len(sorted_bonus))]
        bonus_numbers = [num for num, score in top_bonus_candidates]
        bonus_scores = [score for num, score in top_bonus_candidates]
        
        # Apply softmax normalization with temperature
        bonus_weights = _softmax_with_temperature(bonus_scores, temperature)
        
        # Apply bonus weight to reduce bonus score influence
        bonus_scores_weighted = [score * bonus_weight for score in bonus_scores]
    else:
        # Original behavior: use top bonus numbers
        top_bonus_numbers = [num for num, score in sorted_bonus[:top_bonus]]
        bonus_numbers = top_bonus_numbers
        bonus_weights = None
        bonus_scores_weighted = None
    
    # Safety check for combination explosion
    max_combinations = len(list(itertools.combinations(range(top_white), 5))) * len(bonus_numbers)
    safety_threshold = 1000000  # 1M combinations
    
    if max_combinations > safety_threshold:
        print(f"[Ensemble] Warning: {max_combinations:,} combinations exceeds safety threshold")
        # Reduce top_white to keep combinations manageable
        while max_combinations > safety_threshold and top_white > 10:
            top_white -= 1
            top_white_numbers = top_white_numbers[:top_white]
            max_combinations = len(list(itertools.combinations(range(top_white), 5))) * len(bonus_numbers)
        print(f"[Ensemble] Reduced to top_white={top_white}, {max_combinations:,} combinations")
    
    # Generate all combinations
    combinations = []
    
    # Generate all 5-number combinations from top white numbers
    for white_combo in itertools.combinations(top_white_numbers, 5):
        white_combo_sorted = sorted(white_combo)  # Ensure sorted order
        
        # Calculate white combination score (average of ensemble scores)
        white_score = np.mean([ens_white[num] for num in white_combo_sorted])
        
        # For each bonus number (with diversity sampling if enabled)
        if bonus_weights is not None:
            # Weighted random sampling for bonus numbers
            # Generate one combination per white combo with weighted bonus selection
            bonus_idx = np.random.choice(len(bonus_numbers), p=bonus_weights)
            bonus_num = bonus_numbers[bonus_idx]
            
            # Use weighted bonus score for total score calculation
            bonus_score = bonus_scores_weighted[bonus_idx]
            
            
            # Total combination score
            total_score = white_score + bonus_score
            
            combinations.append({
                'white_numbers': white_combo_sorted,
                'bonus_number': bonus_num,
                'white_score': white_score,
                'bonus_score': bonus_score,
                'total_score': total_score
            })
        else:
            # Original behavior: use all bonus numbers
            for bonus_num in bonus_numbers:
                bonus_score = ens_bonus[bonus_num]
                
                # Total combination score
                total_score = white_score + bonus_score
                
                combinations.append({
                    'white_numbers': white_combo_sorted,
                    'bonus_number': bonus_num,
                    'white_score': white_score,
                    'bonus_score': bonus_score,
                    'total_score': total_score
                })
    
    # Sort by total score descending and take top N
    combinations.sort(key=lambda x: x['total_score'], reverse=True)
    top_combinations = combinations[:topN]
    
    return top_combinations


def print_ensemble_summary(ensemble_scores: Dict[str, Dict[int, float]], game_name: str) -> None:
    """
    Print summary of ensemble scores.
    
    Args:
        ensemble_scores: Ensemble scores from ensemble_number_scores
        game_name: Game name for logging
    """
    print(f"[Ensemble] {game_name.upper()} ensemble scores:")
    
    for ball_type in ['white', 'bonus']:
        scores = ensemble_scores[ball_type]
        print(f"  {ball_type.upper()} balls:")
        
        if scores:
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            
            # Print top 5
            print(f"    - Top 5 by ensemble score:")
            for i, (num, score) in enumerate(sorted_scores[:5]):
                print(f"      {i+1}. Number {num:2d}: {score:.4f}")
            
            # Print statistics
            score_values = list(scores.values())
            avg_score = np.mean(score_values)
            print(f"    - Score statistics: avg {avg_score:.4f}, min {min(score_values):.4f}, max {max(score_values):.4f}")
        else:
            print(f"    - No scores available")
        
        print()


def print_candidate_summary(candidates: List[Dict[str, Any]], game_name: str, topN: int) -> None:
    """
    Print summary of top candidate combinations.
    
    Args:
        candidates: Candidate combinations from generate_candidate_combos
        game_name: Game name for logging
        topN: Number of top candidates to show
    """
    print(f"[Candidates] {game_name.upper()} top {min(10, len(candidates))} combinations:")
    
    for i, combo in enumerate(candidates[:10]):
        white_nums = combo['white_numbers']
        bonus_num = combo['bonus_number']
        total_score = combo['total_score']
        
        white_str = ' '.join(f"{num:2d}" for num in white_nums)
        print(f"  {i+1:2d}. [{white_str}] + {bonus_num:2d} = {total_score:.4f}")
    
    if len(candidates) > 10:
        print(f"  ... and {len(candidates) - 10} more combinations")
    
    print(f"[Candidates] Generated {len(candidates)} total combinations")
    print()


def _softmax_with_temperature(scores: List[float], temperature: float = 1.0) -> np.ndarray:
    """
    Apply softmax normalization with temperature scaling.
    
    Args:
        scores: List of scores to normalize
        temperature: Temperature parameter (higher = more uniform, lower = more peaked)
        
    Returns:
        Normalized probability distribution
    """
    scores_array = np.array(scores)
    
    # Apply temperature scaling
    scaled_scores = scores_array / temperature
    
    # Softmax normalization
    exp_scores = np.exp(scaled_scores - np.max(scaled_scores))  # Subtract max for numerical stability
    softmax_probs = exp_scores / np.sum(exp_scores)
    
    return softmax_probs
