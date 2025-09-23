"""
Prediction pipeline for lottery number generation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
import json
import hashlib
from datetime import datetime

from .utils import load_config, load_rules, validate_draws, calculate_config_hash, get_upto_draw_id
from .features import build_number_features, print_feature_summary
from .scoring import score_numbers, print_score_summary
from .simulate import simulate_number_hist, print_simulation_summary
from .ensemble import ensemble_number_scores, generate_candidate_combos, print_ensemble_summary, print_candidate_summary
from .export import export_predictions, print_export_summary


def run(game_name: str, mode: str = "dev") -> None:
    """
    Main prediction pipeline for a given game.
    
    Args:
        game_name: Game name ('powerball' or 'megamillions')
        mode: Simulation mode ('dev' or 'ops')
    """
    print(f"[Predict] Starting prediction pipeline for {game_name}")
    
    # Load configuration
    config_path = f"config/{game_name}.yml"
    config = load_config(config_path)
    print(f"[Predict] load config ... OK")
    
    # Load data
    data_path = f"data/{game_name}_results_updated.csv" if game_name == 'powerball' else f"data/mega_millions_results_updated.csv"
    df = pd.read_csv(data_path)
    print(f"[Predict] load data ... OK")
    
    # Load rules for validation
    rules = load_rules("rules.yml")
    game_rules_key = 'mega_millions' if game_name == 'megamillions' else game_name
    game_rules = rules[game_rules_key]
    bonus_col = 'PB' if game_name == 'powerball' else 'Mega Ball'
    
    # Validate data
    validate_draws(df, game_rules, bonus_col, game_name)
    print(f"[Predict] validate data ... OK")
    
    # Build features
    print(f"[Predict] build features ...")
    features = build_number_features(df, game_rules, config)
    print_feature_summary(features, game_name)
    print(f"[Predict] build features ... OK")
    
    # Score ML-lite
    print(f"[Predict] score ml ...")
    ml_scores = score_numbers(features, config)
    print_score_summary(ml_scores, game_name)
    print(f"[Predict] score ml ... OK")
    
    # Simulate
    print(f"[Predict] simulate ...")
    sim_results = simulate_number_hist(game_rules, config, mode=mode)
    print_simulation_summary(sim_results, game_name, config, mode)
    print(f"[Predict] simulate ... OK")
    
    # Ensemble
    print(f"[Predict] ensemble ...")
    ensemble_scores = ensemble_number_scores(
        ml_scores['white'], ml_scores['bonus'],
        sim_results['white_norm'], sim_results['bonus_norm'],
        config
    )
    print_ensemble_summary(ensemble_scores, game_name)
    print(f"[Predict] ensemble ... OK")
    
    # Generate candidates
    print(f"[Predict] generate candidates ...")
    candidates = generate_candidate_combos(
        ensemble_scores['white'], ensemble_scores['bonus'],
        config, game_rules
    )
    print_candidate_summary(candidates, game_name, config['candidate']['topN'])
    print(f"[Predict] generate candidates ... OK")
    
    # Export artifacts
    print(f"[Predict] export ...")
    
    # Prepare metadata
    config_hash = calculate_config_hash(config_path)
    upto_draw_id = get_upto_draw_id(df, game_name)
    seed = config['simulate']['seed']
    
    meta = {
        'config_hash': config_hash,
        'upto_draw_id': upto_draw_id,
        'seed': seed,
        'row_count': len(df),
        'config_file': config_path,
        'bonus_diversity': config.get('candidate', {}).get('bonus_diversity', {})
    }
    
    print_export_summary(game_name, candidates, meta)
    export_predictions(game_name, candidates, meta)
    print(f"[Predict] export ... OK")
    
    print(f"[Predict] DONE")
