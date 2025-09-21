#!/usr/bin/env python3
"""
Lottery ML System - Main Entry Point
Phase 1: ML-lite prediction pipeline
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.utils import load_rules, validate_draws
from core.predict import run as predict_run
import pandas as pd


def main():
    """Main entry point with command line argument support"""
    if len(sys.argv) < 3:
        print("Usage: python main.py <command> <game>")
        print("Commands: predict, check")
        print("Games: powerball, megamillions")
        return False
    
    command = sys.argv[1].lower()
    game = sys.argv[2].lower()
    
    if command not in ['predict', 'check']:
        print(f"Unknown command: {command}")
        print("Available commands: predict, check")
        return False
    
    if game not in ['powerball', 'megamillions']:
        print(f"Unknown game: {game}")
        print("Available games: powerball, megamillions")
        return False
    
    if command == 'predict':
        print(f"Running prediction pipeline for {game}")
        try:
            predict_run(game)
            return True
        except Exception as e:
            print(f"Prediction failed: {e}")
            return False
    
    elif command == 'check':
        print(f"Running check pipeline for {game} (NO-OP)")
        # TODO: Implement check functionality
        return True


def validate_all():
    """Legacy validation function for Phase 0.5 compatibility"""
    print("Phase 0.5 initialized. Validating datasets...")
    print("=" * 50)
    
    # rules.yml 로드
    rules = load_rules("rules.yml")
    
    # 게임별 검증 설정
    games = [
        {
            'name': 'powerball',
            'data_file': 'data/powerball_results_updated.csv',
            'rules': rules['powerball'],
            'bonus_col': 'PB'
        },
        {
            'name': 'megamillions',
            'data_file': 'data/mega_millions_results_updated.csv',
            'rules': rules['mega_millions'],
            'bonus_col': 'Mega Ball'
        }
    ]
    
    # 각 게임에 대해 데이터 검증 실행
    for game_info in games:
        try:
            game_name = game_info['name']
            data_file = game_info['data_file']
            game_rules = game_info['rules']
            bonus_col = game_info['bonus_col']
            
            print(f"\n🔍 Validating {game_name.upper()} data...")
            
            # 데이터 로드
            df = pd.read_csv(data_file)
            
            # 날짜별 규칙에 따른 데이터 검증
            validate_draws(df, game_rules, bonus_col, game_name)
            
            print(f"✅ {game_name.upper()} validation completed successfully!")
            
        except Exception as e:
            print(f"❌ {game_name.upper()} validation failed: {e}")
            return False
    
    print("\n" + "=" * 50)
    print("All validations complete ✅")
    return True


if __name__ == "__main__":
    # If no arguments provided, run legacy validation
    if len(sys.argv) == 1:
        success = validate_all()
    else:
        success = main()
    sys.exit(0 if success else 1)
