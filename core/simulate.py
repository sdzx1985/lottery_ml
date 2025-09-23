"""
Simulation engine for lottery number generation
"""

import numpy as np
from typing import Dict, Any, List
from collections import defaultdict


def simulate_number_hist(game_rules: List[Dict[str, Any]], config: Dict[str, Any], mode: str = "dev") -> Dict[str, Any]:
    """
    Simulate lottery draws and create number histograms.
    
    Args:
        game_rules: Game rules list for number ranges
        config: Configuration with simulate parameters
        mode: Simulation mode ("dev" or "ops")
        
    Returns:
        Dictionary with raw counts and normalized histograms
    """
    # Get simulation parameters
    if mode == "dev":
        total_samples = config['simulate']['dev_samples']
    elif mode == "ops":
        total_samples = config['simulate']['ops_samples']
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'dev' or 'ops'")
    
    batch_size = config['simulate']['batch_size']
    seed = config['simulate']['seed']
    
    print(f"  Running {mode.upper()} mode simulation with {total_samples:,} samples...")
    
    # Get current rule for number ranges
    # Use latest rule (assuming data is sorted by date desc)
    current_rule = game_rules[-1]  # Latest rule
    white_max = current_rule['white_max']
    bonus_max = current_rule['bonus_max']
    
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Initialize histograms
    white_hist = defaultdict(int)
    bonus_hist = defaultdict(int)
    
    # Process in batches
    remaining_samples = total_samples
    batch_num = 0
    
    while remaining_samples > 0:
        current_batch_size = min(batch_size, remaining_samples)
        
        # Generate white numbers (5 per draw, no duplicates within each draw)
        white_numbers = _generate_white_numbers_batch(current_batch_size, white_max)
        
        # Generate bonus numbers (1 per draw)
        bonus_numbers = _generate_bonus_numbers_batch(current_batch_size, bonus_max)
        
        # Update histograms
        for i in range(current_batch_size):
            # Count white numbers
            for num in white_numbers[i]:
                white_hist[num] += 1
            
            # Count bonus number
            bonus_hist[bonus_numbers[i]] += 1
        
        remaining_samples -= current_batch_size
        batch_num += 1
        
        # Progress logging
        processed_samples = total_samples - remaining_samples
        progress_percent = (processed_samples / total_samples) * 100
        
        if mode == "ops" and batch_num % 20 == 0:  # More frequent logging for ops mode
            print(f"    Progress: {progress_percent:.1f}% ({processed_samples:,}/{total_samples:,} samples)")
        elif mode == "dev" and batch_num % 10 == 0:  # Less frequent for dev mode
            print(f"    Progress: {progress_percent:.1f}% ({processed_samples:,}/{total_samples:,} samples)")
    
    # Normalize histograms
    white_norm = _normalize_histogram(white_hist)
    bonus_norm = _normalize_histogram(bonus_hist)
    
    # Convert defaultdicts to regular dicts
    result = {
        "white": dict(white_hist),
        "bonus": dict(bonus_hist),
        "white_norm": dict(white_norm),
        "bonus_norm": dict(bonus_norm)
    }
    
    return result


def _generate_white_numbers_batch(batch_size: int, white_max: int) -> np.ndarray:
    """
    Generate a batch of white number combinations (5 numbers per draw, no duplicates).
    
    Args:
        batch_size: Number of draws to generate
        white_max: Maximum white number value
        
    Returns:
        Array of shape (batch_size, 5) with white number combinations
    """
    # Generate all possible combinations at once
    all_numbers = np.random.randint(1, white_max + 1, size=(batch_size, 10))  # Generate extra for sampling
    
    # For each draw, select 5 unique numbers
    white_numbers = np.zeros((batch_size, 5), dtype=int)
    
    for i in range(batch_size):
        # Get unique numbers from the generated numbers
        unique_nums = np.unique(all_numbers[i])
        
        # If we don't have enough unique numbers, generate more
        while len(unique_nums) < 5:
            additional = np.random.randint(1, white_max + 1, size=10)
            unique_nums = np.unique(np.concatenate([unique_nums, additional]))
        
        # Select 5 numbers randomly from unique numbers
        selected = np.random.choice(unique_nums, size=5, replace=False)
        white_numbers[i] = np.sort(selected)  # Sort for consistency
    
    return white_numbers


def _generate_bonus_numbers_batch(batch_size: int, bonus_max: int) -> np.ndarray:
    """
    Generate a batch of bonus numbers.
    
    Args:
        batch_size: Number of draws to generate
        bonus_max: Maximum bonus number value
        
    Returns:
        Array of shape (batch_size,) with bonus numbers
    """
    return np.random.randint(1, bonus_max + 1, size=batch_size)


def _normalize_histogram(hist: Dict[int, int]) -> Dict[int, float]:
    """
    Normalize histogram counts to [0, 1] range.
    
    Args:
        hist: Dictionary of number -> count
        
    Returns:
        Normalized dictionary with values in [0, 1] range
    """
    if not hist:
        return {}
    
    counts = list(hist.values())
    min_count = min(counts)
    max_count = max(counts)
    
    # Handle constant distribution
    if max_count == min_count:
        return {num: 0.0 for num in hist.keys()}
    
    # Min-max normalization
    normalized = {}
    for num, count in hist.items():
        normalized[num] = (count - min_count) / (max_count - min_count)
    
    return normalized


def print_simulation_summary(sim_results: Dict[str, Any], game_name: str, config: Dict[str, Any], mode: str = "dev") -> None:
    """
    Print summary of simulation results for verification.
    
    Args:
        sim_results: Simulation results from simulate_number_hist
        game_name: Game name for logging
        config: Configuration for total samples
        mode: Simulation mode ("dev" or "ops")
    """
    if mode == "dev":
        total_samples = config['simulate']['dev_samples']
    elif mode == "ops":
        total_samples = config['simulate']['ops_samples']
    else:
        total_samples = config['simulate']['dev_samples']  # fallback
    
    print(f"[Simulate] {game_name.upper()} simulation summary ({mode.upper()} mode):")
    
    for ball_type in ['white', 'bonus']:
        hist = sim_results[ball_type]
        norm_hist = sim_results[f"{ball_type}_norm"]
        
        print(f"  {ball_type.upper()} balls:")
        
        # Calculate expected total
        if ball_type == 'white':
            expected_total = total_samples * 5  # 5 white numbers per draw
        else:
            expected_total = total_samples  # 1 bonus number per draw
        
        actual_total = sum(hist.values())
        print(f"    - Total counts: {actual_total} (expected: {expected_total})")
        print(f"    - Coverage: {len(hist)} numbers appeared")
        
        # Print top 5 by normalized score
        if norm_hist:
            sorted_norm = sorted(norm_hist.items(), key=lambda x: x[1], reverse=True)
            print(f"    - Top 5 by normalized score:")
            for i, (num, score) in enumerate(sorted_norm[:5]):
                count = hist.get(num, 0)
                print(f"      {i+1}. Number {num:2d}: {score:.4f} (count: {count})")
        
        print()
