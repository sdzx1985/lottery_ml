"""
Core utilities for data loading and validation
"""

import yaml
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple
import hashlib


def load_rules(path: str) -> Dict[str, Any]:
    """
    rules.yml 파일을 로드합니다.
    
    Args:
        path: rules.yml 파일 경로
        
    Returns:
        규칙 딕셔너리
    """
    with open(path, 'r', encoding='utf-8') as file:
        rules = yaml.safe_load(file)
    return rules


def get_rules(draw_date: str, rules: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    주어진 날짜에 해당하는 규칙을 반환합니다.
    
    Args:
        draw_date: 추첨 날짜 (MM/DD/YYYY 형식)
        rules: 게임별 규칙 리스트
        
    Returns:
        해당 날짜의 규칙 딕셔너리
        
    Raises:
        ValueError: 해당 날짜에 맞는 규칙을 찾을 수 없는 경우
    """
    # 날짜 형식 변환 (MM/DD/YYYY -> YYYY-MM-DD)
    try:
        parsed_date = pd.to_datetime(draw_date, format="%m/%d/%Y").strftime("%Y-%m-%d")
    except ValueError:
        raise ValueError(f"Invalid date format: {draw_date}")
    
    # 해당 날짜에 맞는 규칙 찾기
    for rule in rules:
        start_date = rule['start']
        end_date = rule['end']
        
        if parsed_date >= start_date:
            if end_date is None or parsed_date <= end_date:
                return rule
    
    raise ValueError(f"No rule found for date: {draw_date}")


def validate_draws(df: pd.DataFrame, rules: List[Dict[str, Any]], bonus_col: str, game_name: str) -> bool:
    """
    날짜별 규칙에 따라 복권 데이터를 검증합니다.
    
    Args:
        df: 검증할 데이터프레임
        rules: 게임별 규칙 리스트
        bonus_col: 보너스 번호 컬럼명 ('PB' 또는 'Mega Ball')
        game_name: 게임 이름
        
    Returns:
        검증 통과 여부
        
    Raises:
        ValueError: 검증 실패 시
    """
    print(f"Validating {game_name} data with historical rules...")
    print(f"Data shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    invalid_rows = []
    
    for idx, row in df.iterrows():
        try:
            # 해당 날짜의 규칙 가져오기
            rule = get_rules(row['Draw Date'], rules)
            white_max = rule['white_max']
            bonus_max = rule['bonus_max']
            
            # Winning Numbers 검증
            numbers_str = str(row['Winning Numbers']).strip()
            numbers = [int(x) for x in numbers_str.split()]
            
            # 개수 검증 (5개여야 함)
            if len(numbers) != 5:
                invalid_rows.append(f"Row {idx}: Expected 5 numbers, got {len(numbers)}")
                continue
            
            # 범위 검증
            for num in numbers:
                if not (1 <= num <= white_max):
                    invalid_rows.append(f"Row {idx}: Number {num} out of range [1, {white_max}] for date {row['Draw Date']}")
                    break
            
            # 중복 검증
            if len(set(numbers)) != len(numbers):
                invalid_rows.append(f"Row {idx}: Duplicate numbers found")
                continue
            
            # 보너스 번호 검증
            bonus_num = int(row[bonus_col])
            if not (1 <= bonus_num <= bonus_max):
                invalid_rows.append(f"Row {idx}: Bonus number {bonus_num} out of range [1, {bonus_max}] for date {row['Draw Date']}")
                
        except (ValueError, AttributeError) as e:
            invalid_rows.append(f"Row {idx}: Validation error - {e}")
    
    # 검증 결과 출력
    if invalid_rows:
        print(f"Validation failed for {game_name}:")
        for error in invalid_rows[:10]:  # 처음 10개 오류만 출력
            print(f"  - {error}")
        if len(invalid_rows) > 10:
            print(f"  ... and {len(invalid_rows) - 10} more errors")
        raise ValueError(f"Validation failed: {len(invalid_rows)} errors found")
    
    print(f"Validation passed for {game_name} ({len(df)} rows)")
    return True


def load_config(config_path: str) -> Dict[str, Any]:
    """
    YAML 설정 파일을 로드합니다.
    
    Args:
        config_path: YAML 파일 경로
        
    Returns:
        설정 딕셔너리
    """
    with open(config_path, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    return config


def load_and_validate_data(data_path: str, config_path: str) -> pd.DataFrame:
    """
    데이터를 로드하고 검증합니다.
    
    Args:
        data_path: CSV 데이터 파일 경로
        config_path: YAML 설정 파일 경로
        
    Returns:
        검증된 데이터프레임
    """
    # 설정 로드
    config = load_config(config_path)
    
    # 데이터 로드
    df = pd.read_csv(data_path)
    
    # 데이터 검증
    validate_draws(df, config)
    
    return df


def get_game_config(game_name: str) -> Dict[str, Any]:
    """
    게임별 설정을 가져옵니다.
    
    Args:
        game_name: 게임 이름 ('powerball' 또는 'megamillions')
        
    Returns:
        게임 설정 딕셔너리
    """
    config_dir = Path("config")
    
    if game_name.lower() == 'powerball':
        config_path = config_dir / "powerball.yml"
    elif game_name.lower() == 'megamillions':
        config_path = config_dir / "megamillions.yml"
    else:
        raise ValueError(f"Unknown game: {game_name}")
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    return load_config(str(config_path))


def get_data_path(game_name: str) -> str:
    """
    게임별 데이터 파일 경로를 가져옵니다.
    
    Args:
        game_name: 게임 이름 ('powerball' 또는 'megamillions')
        
    Returns:
        데이터 파일 경로
    """
    data_dir = Path("data")
    
    if game_name.lower() == 'powerball':
        data_path = data_dir / "powerball_results_updated.csv"
    elif game_name.lower() == 'megamillions':
        data_path = data_dir / "mega_millions_results_updated.csv"
    else:
        raise ValueError(f"Unknown game: {game_name}")
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    return str(data_path)


def calculate_config_hash(config_path: str) -> str:
    """
    Calculate SHA256 hash of configuration file for reproducibility.
    
    Args:
        config_path: Path to configuration YAML file
        
    Returns:
        SHA256 hash string
    """
    with open(config_path, 'r', encoding='utf-8') as file:
        config_content = file.read()
    
    return hashlib.sha256(config_content.encode('utf-8')).hexdigest()


def get_upto_draw_id(df: pd.DataFrame, game_name: str) -> str:
    """
    Get the latest draw ID from the dataset.
    
    Args:
        df: Dataset dataframe
        game_name: Game name
        
    Returns:
        Latest draw ID string
    """
    latest_date = df['Draw Date'].iloc[0]  # Assuming data is sorted by date desc
    parsed_date = pd.to_datetime(latest_date, format="%m/%d/%Y")
    return f"{game_name.upper()}-{parsed_date.strftime('%Y-%m-%d')}-001"
