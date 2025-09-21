"""
ML-lite scoring and normalization for lottery numbers
"""

import numpy as np
from typing import Dict, Any, List


def score_numbers(features: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Dict[int, float]]:
    """
    Calculate ML-lite scores for numbers using weighted features and normalization.
    
    Args:
        features: Feature dictionary from build_number_features
        config: Configuration with ml.weights
        
    Returns:
        Dictionary with normalized ML scores for white and bonus numbers
    """
    weights = config['ml']['weights']
    w_freq = weights['w_freq']
    w_decayed = weights['w_decayed']
    w_recency = weights['w_recency']
    
    result = {}
    
    for ball_type in ['white', 'bonus']:
        ball_features = features[ball_type]
        
        # Extract feature values
        freq_raw = ball_features['freq_raw']
        freq_decayed = ball_features['freq_decayed']
        recency_score = ball_features['recency_score']
        
        # Normalize features
        freq_raw_norm = _min_max_normalize(freq_raw)
        freq_decayed_norm = _min_max_normalize(freq_decayed)
        recency_score_norm = _min_max_normalize(recency_score)
        
        # Calculate ML-lite scores
        ml_scores = {}
        for num in freq_raw.keys():
            # ML score = w_freq * norm(freq_raw) + w_decayed * norm(freq_decayed) + w_recency * (1 - norm(recency_score))
            ml_score = (
                w_freq * freq_raw_norm[num] +
                w_decayed * freq_decayed_norm[num] +
                w_recency * (1 - recency_score_norm[num])
            )
            ml_scores[num] = ml_score
        
        # Normalize final ML scores
        ml_scores_norm = _min_max_normalize(ml_scores)
        result[ball_type] = ml_scores_norm
    
    return result


def _min_max_normalize(values: Dict[int, float]) -> Dict[int, float]:
    """
    Min-max normalization of a dictionary of values to [0, 1] range.
    Handles constant distributions by returning 0 for all values.
    
    Args:
        values: Dictionary of number -> value
        
    Returns:
        Normalized dictionary with values in [0, 1] range
    """
    if not values:
        return {}
    
    value_list = list(values.values())
    min_val = min(value_list)
    max_val = max(value_list)
    
    # Handle constant distribution
    if max_val == min_val:
        return {num: 0.0 for num in values.keys()}
    
    # Min-max normalization
    normalized = {}
    for num, val in values.items():
        normalized[num] = (val - min_val) / (max_val - min_val)
    
    return normalized


def print_score_summary(scores: Dict[str, Dict[int, float]], game_name: str) -> None:
    """
    Print summary of ML-lite scores for verification.
    
    Args:
        scores: Score dictionary from score_numbers
        game_name: Game name for logging
    """
    print(f"[Scoring] {game_name.upper()} ML-lite scores:")
    
    for ball_type in ['white', 'bonus']:
        ball_scores = scores[ball_type]
        print(f"  {ball_type.upper()} balls:")
        
        if ball_scores:
            # Sort by score descending
            sorted_scores = sorted(ball_scores.items(), key=lambda x: x[1], reverse=True)
            
            # Print top 5
            print(f"    - Top 5 by ML score:")
            for i, (num, score) in enumerate(sorted_scores[:5]):
                print(f"      {i+1}. Number {num:2d}: {score:.4f}")
            
            # Print statistics
            score_values = list(ball_scores.values())
            avg_score = np.mean(score_values)
            print(f"    - Score statistics: avg {avg_score:.4f}, min {min(score_values):.4f}, max {max(score_values):.4f}")
        else:
            print(f"    - No scores available")
        
        print()
