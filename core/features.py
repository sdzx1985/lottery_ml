"""
Feature builders for lottery number analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from collections import defaultdict


def build_number_features(df: pd.DataFrame, game_rules: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build number-level features (frequency, decayed frequency, recency) for white and bonus numbers.
    
    Args:
        df: DataFrame with Draw Date, Winning Numbers, PB/Mega Ball columns
        game_rules: Game rules list for number ranges
        config: Configuration with ml.decay_alpha and ml.recency_beta
        
    Returns:
        Dictionary with white and bonus number features
    """
    # Get current rule for number ranges
    latest_date = df['Draw Date'].iloc[0]  # Assuming data is sorted by date desc
    current_rule = _get_current_rule(latest_date, game_rules)
    
    white_max = current_rule['white_max']
    bonus_max = current_rule['bonus_max']
    
    # Get ML parameters
    decay_alpha = config['ml']['decay_alpha']
    recency_beta = config['ml']['recency_beta']
    
    # Sort by date ascending for chronological processing
    df_sorted = df.sort_values('Draw Date').reset_index(drop=True)
    
    # Initialize feature dictionaries
    white_features = {
        'freq_raw': defaultdict(int),
        'freq_decayed': defaultdict(float),
        'recency_score': defaultdict(float)
    }
    bonus_features = {
        'freq_raw': defaultdict(int),
        'freq_decayed': defaultdict(float),
        'recency_score': defaultdict(float)
    }
    
    # Track last occurrence for each number
    white_last_occurrence = {}
    bonus_last_occurrence = {}
    
    # Process each draw chronologically
    for i, row in df_sorted.iterrows():
        # Parse winning numbers
        winning_numbers = [int(x) for x in row['Winning Numbers'].split()]
        bonus_number = int(row['PB'] if 'PB' in row else row['Mega Ball'])
        
        # Process white numbers
        for num in winning_numbers:
            if 1 <= num <= white_max:
                # Raw frequency
                white_features['freq_raw'][num] += 1
                
                # Decayed frequency
                if num in white_last_occurrence:
                    gap = i - white_last_occurrence[num]
                    decay_weight = decay_alpha ** gap
                else:
                    decay_weight = 1.0  # First occurrence
                white_features['freq_decayed'][num] += decay_weight
                
                # Update last occurrence
                white_last_occurrence[num] = i
        
        # Process bonus number
        if 1 <= bonus_number <= bonus_max:
            # Raw frequency
            bonus_features['freq_raw'][bonus_number] += 1
            
            # Decayed frequency
            if bonus_number in bonus_last_occurrence:
                gap = i - bonus_last_occurrence[bonus_number]
                decay_weight = decay_alpha ** gap
            else:
                decay_weight = 1.0  # First occurrence
            bonus_features['freq_decayed'][bonus_number] += decay_weight
            
            # Update last occurrence
            bonus_last_occurrence[bonus_number] = i
    
    # Calculate recency scores (based on final state)
    total_draws = len(df_sorted)
    for num in range(1, white_max + 1):
        if num in white_last_occurrence:
            gap = total_draws - 1 - white_last_occurrence[num]
            white_features['recency_score'][num] = 1 - np.exp(-recency_beta * gap)
        else:
            white_features['recency_score'][num] = 1.0  # Never appeared
    
    for num in range(1, bonus_max + 1):
        if num in bonus_last_occurrence:
            gap = total_draws - 1 - bonus_last_occurrence[num]
            bonus_features['recency_score'][num] = 1 - np.exp(-recency_beta * gap)
        else:
            bonus_features['recency_score'][num] = 1.0  # Never appeared
    
    # Convert defaultdicts to regular dicts
    result = {
        'white': {
            'freq_raw': dict(white_features['freq_raw']),
            'freq_decayed': dict(white_features['freq_decayed']),
            'recency_score': dict(white_features['recency_score'])
        },
        'bonus': {
            'freq_raw': dict(bonus_features['freq_raw']),
            'freq_decayed': dict(bonus_features['freq_decayed']),
            'recency_score': dict(bonus_features['recency_score'])
        }
    }
    
    return result


def _get_current_rule(draw_date: str, rules: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Get the current rule for a given date.
    
    Args:
        draw_date: Date string in MM/DD/YYYY format
        rules: List of game rules
        
    Returns:
        Current rule dictionary
    """
    parsed_date = pd.to_datetime(draw_date, format="%m/%d/%Y").strftime("%Y-%m-%d")
    
    for rule in rules:
        start_date = rule['start']
        end_date = rule['end']
        
        if parsed_date >= start_date:
            if end_date is None or parsed_date <= end_date:
                return rule
    
    # Fallback to latest rule if no match
    return rules[-1]


def print_feature_summary(features: Dict[str, Any], game_name: str) -> None:
    """
    Print summary of computed features for verification.
    
    Args:
        features: Feature dictionary from build_number_features
        game_name: Game name for logging
    """
    print(f"[Features] {game_name.upper()} feature summary:")
    
    for ball_type in ['white', 'bonus']:
        ball_features = features[ball_type]
        print(f"  {ball_type.upper()} balls:")
        
        # Raw frequency summary
        freq_raw = ball_features['freq_raw']
        total_appearances = sum(freq_raw.values())
        print(f"    - Raw frequency: {len(freq_raw)} numbers appeared, total {total_appearances} appearances")
        
        # Decayed frequency summary
        freq_decayed = ball_features['freq_decayed']
        total_decayed = sum(freq_decayed.values())
        print(f"    - Decayed frequency: total {total_decayed:.2f}")
        
        # Recency score summary
        recency_scores = ball_features['recency_score']
        avg_recency = np.mean(list(recency_scores.values()))
        print(f"    - Recency score: avg {avg_recency:.3f}")
        
        # Sample top numbers
        if freq_raw:
            top_numbers = sorted(freq_raw.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"    - Top 5 by frequency: {top_numbers}")
        
        print()
