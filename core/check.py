"""
Check functionality for comparing predictions with actual winning numbers
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict


def run(game_name: str) -> None:
    """
    Main check pipeline for comparing predictions with actual winning numbers.
    
    Args:
        game_name: Game name ('powerball' or 'megamillions')
    """
    print(f"[Check] Starting check pipeline for {game_name}")
    
    # Load latest predictions
    predictions = _load_latest_predictions(game_name)
    if not predictions:
        print(f"[Check] No predictions found for {game_name}")
        return
    
    print(f"[Check] Loaded {len(predictions['results'])} predictions from {predictions['generated_at']}")
    
    # Get user input for winning numbers
    winning_numbers, bonus_number, draw_date = _get_user_input(game_name)
    
    # Compare predictions with winning numbers
    hit_stats = _compare_predictions(predictions['results'], winning_numbers, bonus_number, game_name)
    
    # Print results
    _print_hit_summary(hit_stats, draw_date, game_name)


def _load_latest_predictions(game_name: str) -> Dict[str, Any]:
    """
    Load the latest predictions from artifacts directory.
    
    Args:
        game_name: Game name
        
    Returns:
        Predictions dictionary or None if not found
    """
    artifacts_dir = Path("artifacts") / game_name / "runs"
    
    if not artifacts_dir.exists():
        print(f"[Check] No artifacts directory found: {artifacts_dir}")
        return None
    
    # Find latest run directory
    run_dirs = [d for d in artifacts_dir.iterdir() if d.is_dir()]
    if not run_dirs:
        print(f"[Check] No run directories found in {artifacts_dir}")
        return None
    
    # Sort by timestamp (directory name format: YYYYMMDD_HHMMSS)
    latest_run = sorted(run_dirs, key=lambda x: x.name, reverse=True)[0]
    topn_file = latest_run / "topN.json"
    
    if not topn_file.exists():
        print(f"[Check] No topN.json found in {latest_run}")
        return None
    
    try:
        with open(topn_file, 'r', encoding='utf-8') as f:
            predictions = json.load(f)
        print(f"[Check] Loaded predictions from {topn_file}")
        return predictions
    except Exception as e:
        print(f"[Check] Error loading predictions: {e}")
        return None


def _get_user_input(game_name: str) -> Tuple[List[int], int, str]:
    """
    Get winning numbers from user input.
    
    Args:
        game_name: Game name for prompting
        
    Returns:
        Tuple of (white_numbers, bonus_number, draw_date)
    """
    print(f"\n[Check] Enter winning numbers for {game_name.upper()}:")
    
    # Get draw date
    draw_date = input("Draw Date (e.g., 2025-09-21): ").strip()
    
    # Get white numbers
    bonus_name = "Powerball" if game_name == "powerball" else "Mega Ball"
    print(f"White numbers (5 numbers, separated by space/comma): ", end="")
    white_input = input().strip()
    
    # Get bonus number
    print(f"{bonus_name} number: ", end="")
    bonus_input = input().strip()
    
    # Parse white numbers
    white_numbers = _parse_numbers(white_input, 5)
    if not white_numbers:
        raise ValueError("Invalid white numbers format")
    
    # Parse bonus number
    try:
        bonus_number = int(bonus_input)
    except ValueError:
        raise ValueError(f"Invalid {bonus_name} number: {bonus_input}")
    
    return white_numbers, bonus_number, draw_date


def _parse_numbers(input_str: str, expected_count: int) -> List[int]:
    """
    Parse numbers from user input string.
    
    Args:
        input_str: Input string with numbers
        expected_count: Expected number of numbers
        
    Returns:
        List of parsed numbers
    """
    # Replace commas with spaces and split
    numbers_str = input_str.replace(',', ' ').split()
    
    try:
        numbers = [int(x) for x in numbers_str]
    except ValueError:
        return []
    
    # Check count
    if len(numbers) != expected_count:
        return []
    
    # Check for duplicates
    if len(set(numbers)) != expected_count:
        return []
    
    return sorted(numbers)


def _compare_predictions(predictions: List[Dict[str, Any]], 
                        winning_numbers: List[int], 
                        bonus_number: int, 
                        game_name: str) -> Dict[str, Any]:
    """
    Compare predictions with actual winning numbers.
    
    Args:
        predictions: List of prediction dictionaries
        winning_numbers: Actual winning white numbers
        bonus_number: Actual bonus number
        game_name: Game name
        
    Returns:
        Hit statistics dictionary
    """
    winning_numbers_set = set(winning_numbers)
    hit_stats = {
        'exact_matches': 0,
        'partial_hits': defaultdict(int),
        'total_predictions': len(predictions),
        'winning_numbers': winning_numbers,
        'bonus_number': bonus_number
    }
    
    print(f"\n[Check] Comparing {len(predictions)} predictions with winning numbers:")
    print(f"  Winning numbers: {winning_numbers} + {bonus_number}")
    
    for i, prediction in enumerate(predictions):
        pred_numbers = set(prediction['numbers'])
        pred_bonus = prediction['bonus']
        
        # Count white number matches
        white_matches = len(winning_numbers_set.intersection(pred_numbers))
        bonus_match = (pred_bonus == bonus_number)
        
        # Determine hit category
        if white_matches == 5 and bonus_match:
            hit_stats['exact_matches'] += 1
            hit_category = "5+PB"
        elif white_matches == 5:
            hit_category = "5"
        elif white_matches == 4 and bonus_match:
            hit_category = "4+PB"
        elif white_matches == 4:
            hit_category = "4"
        elif white_matches == 3 and bonus_match:
            hit_category = "3+PB"
        elif white_matches == 3:
            hit_category = "3"
        elif white_matches == 2 and bonus_match:
            hit_category = "2+PB"
        elif white_matches == 1 and bonus_match:
            hit_category = "1+PB"
        elif bonus_match:
            hit_category = "0+PB"
        else:
            hit_category = "0"
        
        hit_stats['partial_hits'][hit_category] += 1
        
        # Print first few matches for verification
        if i < 5:
            print(f"  Prediction {i+1}: {prediction['numbers']} + {pred_bonus} → {hit_category}")
    
    return hit_stats


def _print_hit_summary(hit_stats: Dict[str, Any], draw_date: str, game_name: str) -> None:
    """
    Print hit statistics summary.
    
    Args:
        hit_stats: Hit statistics dictionary
        draw_date: Draw date string
        game_name: Game name
    """
    print(f"\n[Check] Hit Summary for {game_name.upper()} - {draw_date}")
    print("=" * 50)
    
    print(f"Winning Numbers: {hit_stats['winning_numbers']} + {hit_stats['bonus_number']}")
    print(f"Total Predictions: {hit_stats['total_predictions']}")
    print(f"Exact Matches: {hit_stats['exact_matches']}")
    
    print(f"\nPartial Hits Distribution:")
    for category in ["5+PB", "5", "4+PB", "4", "3+PB", "3", "2+PB", "1+PB", "0+PB", "0"]:
        count = hit_stats['partial_hits'][category]
        if count > 0:
            percentage = (count / hit_stats['total_predictions']) * 100
            print(f"  {category:>4}: {count:>3} ({percentage:>5.1f}%)")
    
    # Calculate hit rate
    total_hits = sum(hit_stats['partial_hits'].values())
    hit_rate = (total_hits / hit_stats['total_predictions']) * 100
    print(f"\nOverall Hit Rate: {hit_rate:.1f}%")
    
    if hit_stats['exact_matches'] > 0:
        print(f"🎉 JACKPOT! Found {hit_stats['exact_matches']} exact match(es)!")
    else:
        print("No exact matches found.")

