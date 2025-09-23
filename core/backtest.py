"""
Backtest functionality for evaluating prediction performance on historical data
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict
import copy
import json
import csv
import tempfile
import shutil
from datetime import datetime, timezone

from .utils import load_config, load_rules, validate_draws, calculate_config_hash
from .features import build_number_features
from .scoring import score_numbers
from .simulate import simulate_number_hist
from .ensemble import ensemble_number_scores, generate_candidate_combos


# Global simulation cache to avoid repeated expensive simulations
_sim_cache = {}
_sim_usage_counter = {}  # Track cache usage for logging control


def run_backtest(game_name: str, mode: str = "dev", topN: int = 100) -> Dict[str, Any]:
    """
    Run backtest evaluation on historical data.
    
    Args:
        game_name: Game name ('powerball' or 'megamillions')
        mode: Simulation mode ('dev' or 'ops')
        topN: Number of top predictions to evaluate
        
    Returns:
        Backtest results dictionary
    """
    print(f"[Backtest] Starting backtest for {game_name} in {mode.upper()} mode")
    
    # Load configuration
    config_path = f"config/{game_name}.yml"
    config = load_config(config_path)
    print(f"[Backtest] Loaded config from {config_path}")
    
    # Load data
    data_path = f"data/{game_name}_results_updated.csv" if game_name == 'powerball' else f"data/mega_millions_results_updated.csv"
    df = pd.read_csv(data_path)
    print(f"[Backtest] Loaded {len(df)} draws from {data_path}")
    
    # Load rules and validate
    rules = load_rules("rules.yml")
    game_rules_key = 'mega_millions' if game_name == 'megamillions' else game_name
    game_rules = rules[game_rules_key]
    bonus_col = 'PB' if game_name == 'powerball' else 'Mega Ball'
    
    validate_draws(df, game_rules, bonus_col, game_name)
    print(f"[Backtest] Data validation passed")
    
    # Sort by date ascending for chronological processing
    df_sorted = df.sort_values('Draw Date').reset_index(drop=True)
    print(f"[Backtest] Data sorted chronologically")
    
    # Backtest configuration for performance optimization
    backtest_config = _create_backtest_config(config, mode)
    
    # Initialize tracking variables
    min_draws = 100
    hit_distribution = defaultdict(int)
    total_predictions = 0
    total_draws = 0
    detailed_results = []  # Store detailed results for CSV export
    
    print(f"[Backtest] Starting evaluation from draw {min_draws}...")
    
    # Process each draw after minimum training data
    for i in range(min_draws, len(df_sorted) - 1):
        try:
            # Training data: all draws up to current index
            train_data = df_sorted.iloc[:i+1].copy()
            
            # Target: next draw
            target_row = df_sorted.iloc[i+1]
            target_white = [int(x) for x in target_row['Winning Numbers'].split()]
            target_bonus = int(target_row[bonus_col])
            
            # Generate predictions
            predictions = _generate_predictions(
                train_data, config, backtest_config, game_name, mode, topN, game_rules
            )
            
            # Compare with target
            hits = _compare_with_target(predictions, target_white, target_bonus)
            
            # Update statistics
            for hit_category in hits:
                hit_distribution[hit_category] += 1
            total_predictions += len(predictions)
            total_draws += 1
            
            # Store detailed results
            best_hit = _find_best_hit(hits)
            exact_matches = hits.count("5+PB")
            hit_counts = {cat: hits.count(cat) for cat in ["5+PB", "5", "4+PB", "4", "3+PB", "3", "2+PB", "1+PB", "0+PB", "0"]}
            
            detailed_results.append({
                'draw_index': i,
                'draw_date': target_row['Draw Date'],
                'target_white': ' '.join(map(str, target_white)),
                'target_bonus': target_bonus,
                'best_hit': best_hit,
                'exact_matches': exact_matches,
                **hit_counts
            })
            
            # Progress logging
            if total_draws % 100 == 0:
                print(f"[Backtest] Processed {total_draws} draws...")
                
        except Exception as e:
            print(f"[Backtest] Error processing draw {i}: {e}")
            continue
    
    # Calculate final metrics
    metrics = _calculate_metrics(hit_distribution, total_predictions, total_draws)
    
    # Print summary
    _print_backtest_summary(
        game_name, mode, total_draws, total_predictions, 
        hit_distribution, metrics
    )
    
    # Save results to files
    save_path = _save_backtest_results(
        game_name, mode, config_path, total_draws, total_predictions,
        hit_distribution, metrics, detailed_results
    )
    
    return {
        'game_name': game_name,
        'mode': mode,
        'total_draws': total_draws,
        'total_predictions': total_predictions,
        'hit_distribution': dict(hit_distribution),
        'metrics': metrics,
        'save_path': save_path
    }


def _create_backtest_config(config: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """
    Create optimized configuration for backtesting.
    
    Args:
        config: Original configuration
        mode: Simulation mode
        
    Returns:
        Optimized backtest configuration
    """
    backtest_config = copy.deepcopy(config)
    
    if mode == "dev":
        # Reduce simulation samples for faster backtesting
        backtest_config['simulate']['dev_samples'] = 1000
        backtest_config['simulate']['ops_samples'] = 10000
        backtest_config['simulate']['batch_size'] = 1000
        
        # Reduce candidate generation for faster processing
        backtest_config['candidate']['top_white'] = min(20, config['candidate']['top_white'])
        backtest_config['candidate']['top_bonus'] = min(5, config['candidate']['top_bonus'])
    else:
        # Ops mode: use smaller samples than production but larger than dev
        backtest_config['simulate']['dev_samples'] = 10000
        backtest_config['simulate']['ops_samples'] = 100000
        backtest_config['simulate']['batch_size'] = 10000
    
    return backtest_config


def _generate_predictions(train_data: pd.DataFrame, config: Dict[str, Any], 
                         backtest_config: Dict[str, Any], game_name: str, 
                         mode: str, topN: int, game_rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate predictions using cached simulation for performance.
    
    Args:
        train_data: Training data up to current point
        config: Original configuration
        backtest_config: Optimized backtest configuration
        game_name: Game name
        mode: Simulation mode
        topN: Number of predictions to generate
        game_rules: Game rules
        
    Returns:
        List of prediction dictionaries
    """
    # Build features
    features = build_number_features(train_data, game_rules, config)
    
    # Score ML-lite
    ml_scores = score_numbers(features, config)
    
    # Get simulation results (cached)
    sim_results = _get_cached_simulation(game_name, mode, game_rules, backtest_config)
    
    # Ensemble scores
    ensemble_scores = ensemble_number_scores(
        ml_scores['white'], ml_scores['bonus'],
        sim_results['white_norm'], sim_results['bonus_norm'],
        config
    )
    
    # Generate candidates with backtest-optimized config
    candidates = generate_candidate_combos(
        ensemble_scores['white'], ensemble_scores['bonus'],
        backtest_config, game_rules
    )
    
    # Convert to standard format and limit to topN
    predictions = []
    for candidate in candidates[:topN]:
        prediction = {
            "numbers": candidate['white_numbers'],
            "bonus": candidate['bonus_number'],
            "ensemble_score": candidate['total_score']
        }
        predictions.append(prediction)
    
    return predictions


def _get_cached_simulation(game_name: str, mode: str, game_rules: List[Dict[str, Any]], 
                          backtest_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Get simulation results from cache or generate new ones.
    
    Args:
        game_name: Game name
        mode: Simulation mode
        game_rules: Game rules
        backtest_config: Backtest configuration
        
    Returns:
        Simulation results dictionary
    """
    cache_key = f"{game_name}_{mode}"
    
    if cache_key not in _sim_cache:
        print(f"[Backtest] Generating simulation cache for {cache_key}...")
        _sim_cache[cache_key] = simulate_number_hist(game_rules, backtest_config, mode=mode)
        print(f"[Backtest] Simulation cache generated")
        _sim_usage_counter[cache_key] = 0
    else:
        # Increment usage counter
        _sim_usage_counter[cache_key] += 1
        
        # Log cache usage based on mode
        if mode == "dev" and _sim_usage_counter[cache_key] % 500 == 0:
            print(f"[Backtest] Using cached simulation for {cache_key} (used {_sim_usage_counter[cache_key]} times)")
        # ops mode: no cache usage logs
    
    return _sim_cache[cache_key]


def _compare_with_target(predictions: List[Dict[str, Any]], 
                        target_white: List[int], 
                        target_bonus: int) -> List[str]:
    """
    Compare predictions with target winning numbers.
    
    Args:
        predictions: List of prediction dictionaries
        target_white: Target white numbers
        target_bonus: Target bonus number
        
    Returns:
        List of hit categories for each prediction
    """
    target_white_set = set(target_white)
    hits = []
    
    for prediction in predictions:
        # Safe access to prediction structure
        pred_numbers = prediction.get("numbers", [])
        pred_bonus = prediction.get("bonus")
        
        if not pred_numbers or pred_bonus is None:
            print(f"[Backtest] Warning: Invalid prediction structure, skipping")
            hits.append("invalid")
            continue
        
        pred_numbers_set = set(pred_numbers)
        
        # Count matches
        white_matches = len(target_white_set.intersection(pred_numbers_set))
        bonus_match = (pred_bonus == target_bonus)
        
        # Determine hit category
        if white_matches == 5 and bonus_match:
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
        
        hits.append(hit_category)
    
    return hits


def _calculate_metrics(hit_distribution: Dict[str, int], 
                      total_predictions: int, 
                      total_draws: int) -> Dict[str, float]:
    """
    Calculate backtest performance metrics.
    
    Args:
        hit_distribution: Distribution of hit categories
        total_predictions: Total number of predictions made
        total_draws: Total number of draws evaluated
        
    Returns:
        Dictionary of calculated metrics
    """
    if total_predictions == 0:
        return {
            'at_least_3_rate': 0.0,
            'at_least_4_rate': 0.0,
            'exact_match_rate': 0.0,
            'any_hit_rate': 0.0
        }
    
    # Calculate rates
    at_least_3 = sum(hit_distribution[cat] for cat in ["3", "3+PB", "4", "4+PB", "5", "5+PB"])
    at_least_4 = sum(hit_distribution[cat] for cat in ["4", "4+PB", "5", "5+PB"])
    exact_matches = hit_distribution["5+PB"]
    any_hits = sum(hit_distribution.values()) - hit_distribution.get("0", 0)
    
    return {
        'at_least_3_rate': (at_least_3 / total_predictions) * 100,
        'at_least_4_rate': (at_least_4 / total_predictions) * 100,
        'exact_match_rate': (exact_matches / total_predictions) * 100,
        'any_hit_rate': (any_hits / total_predictions) * 100
    }


def _print_backtest_summary(game_name: str, mode: str, total_draws: int, 
                           total_predictions: int, hit_distribution: Dict[str, int], 
                           metrics: Dict[str, float]) -> None:
    """
    Print comprehensive backtest summary.
    
    Args:
        game_name: Game name
        mode: Simulation mode
        total_draws: Total draws evaluated
        total_predictions: Total predictions made
        hit_distribution: Hit distribution
        metrics: Calculated metrics
    """
    print(f"\n[Backtest] ===== {game_name.upper()} BACKTEST SUMMARY ({mode.upper()} MODE) =====")
    print(f"Total Draws Evaluated: {total_draws}")
    print(f"Total Predictions Made: {total_predictions:,}")
    print(f"Predictions per Draw: {total_predictions // total_draws if total_draws > 0 else 0}")
    
    print(f"\nHit Distribution:")
    for category in ["5+PB", "5", "4+PB", "4", "3+PB", "3", "2+PB", "1+PB", "0+PB", "0"]:
        count = hit_distribution.get(category, 0)
        if count > 0:
            percentage = (count / total_predictions) * 100
            print(f"  {category:>4}: {count:>6,} ({percentage:>5.2f}%)")
    
    print(f"\nPerformance Metrics:")
    print(f"  At Least 3 Numbers: {metrics['at_least_3_rate']:.2f}%")
    print(f"  At Least 4 Numbers: {metrics['at_least_4_rate']:.2f}%")
    print(f"  Exact Matches:      {metrics['exact_match_rate']:.2f}%")
    print(f"  Any Hit Rate:       {metrics['any_hit_rate']:.2f}%")
    
    # Performance evaluation
    if metrics['exact_match_rate'] > 0:
        print(f"\n🎉 SUCCESS: Found {hit_distribution.get('5+PB', 0)} exact match(es)!")
    elif metrics['at_least_4_rate'] > 0:
        print(f"\n✅ GOOD: Found {sum(hit_distribution[cat] for cat in ['4', '4+PB', '5', '5+PB'])} high-value hits!")
    elif metrics['at_least_3_rate'] > 0:
        print(f"\n📊 MODERATE: Found {sum(hit_distribution[cat] for cat in ['3', '3+PB', '4', '4+PB', '5', '5+PB'])} decent hits")
    else:
        print(f"\n❌ POOR: No significant hits found")
    
    print(f"=" * 60)


def _find_best_hit(hits: List[str]) -> str:
    """
    Find the best hit category from a list of hits.
    
    Args:
        hits: List of hit categories
        
    Returns:
        Best hit category string
    """
    priority_order = ["5+PB", "5", "4+PB", "4", "3+PB", "3", "2+PB", "1+PB", "0+PB", "0"]
    
    for category in priority_order:
        if category in hits:
            return category
    
    return "0"  # fallback


def _save_backtest_results(game_name: str, mode: str, config_path: str, 
                          total_draws: int, total_predictions: int,
                          hit_distribution: Dict[str, int], metrics: Dict[str, float],
                          detailed_results: List[Dict[str, Any]]) -> str:
    """
    Save backtest results to JSON and CSV files.
    
    Args:
        game_name: Game name
        mode: Simulation mode
        config_path: Path to config file
        total_draws: Total draws evaluated
        total_predictions: Total predictions made
        hit_distribution: Hit distribution dictionary
        metrics: Performance metrics
        detailed_results: Detailed results for CSV
        
    Returns:
        Path to saved results directory
    """
    # Create timestamp-based directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backtest_dir = Path("artifacts") / game_name / "backtests" / timestamp
    backtest_dir.mkdir(parents=True, exist_ok=True)
    
    # Calculate config hash
    config_hash = calculate_config_hash(config_path)
    
    # Create summary data
    summary_data = {
        "game": game_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "mode": mode,
        "total_draws": total_draws,
        "total_predictions": total_predictions,
        "hit_distribution": dict(hit_distribution),
        "hit_rates": metrics
    }
    
    # Save summary.json
    summary_file = backtest_dir / "summary.json"
    _atomic_write_json(summary_file, summary_data)
    
    # Save detailed.csv
    detailed_file = backtest_dir / "detailed.csv"
    _save_detailed_csv(detailed_results, detailed_file)
    
    print(f"[Backtest] Results saved to {backtest_dir}")
    
    return str(backtest_dir)


def _atomic_write_json(file_path: Path, data: Dict[str, Any]) -> None:
    """
    Atomically write JSON data to file using temporary file and rename.
    
    Args:
        file_path: Target file path
        data: Data to write as JSON
    """
    # Create temporary file in same directory
    temp_file = file_path.parent / f".{file_path.name}.tmp"
    
    try:
        # Write to temporary file
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        # Atomic rename
        temp_file.rename(file_path)
        
    except Exception as e:
        # Clean up temporary file on error
        if temp_file.exists():
            temp_file.unlink()
        raise e


def _save_detailed_csv(detailed_results: List[Dict[str, Any]], file_path: Path) -> None:
    """
    Save detailed results to CSV file atomically.
    
    Args:
        detailed_results: List of detailed result dictionaries
        file_path: Target CSV file path
    """
    if not detailed_results:
        return
    
    # Create temporary file
    temp_file = file_path.parent / f".{file_path.name}.tmp"
    
    try:
        with open(temp_file, 'w', newline='', encoding='utf-8') as f:
            fieldnames = detailed_results[0].keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            # Write header
            writer.writeheader()
            
            # Write data
            for row in detailed_results:
                writer.writerow(row)
        
        # Atomic rename
        temp_file.rename(file_path)
        
    except Exception as e:
        # Clean up temporary file on error
        if temp_file.exists():
            temp_file.unlink()
        raise e
