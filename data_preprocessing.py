#!/usr/bin/env python3
"""
데이터 전처리 스크립트
Powerball과 Mega Millions 데이터를 blueprint에 맞는 형식으로 변환
"""

import pandas as pd
import os
from pathlib import Path

def preprocess_powerball_data(input_file, output_file, backup_file):
    """
    Powerball 데이터 전처리
    - Winning Numbers에서 마지막 숫자를 PB 컬럼으로 분리
    - Multiplier 컬럼 제거
    - 최종 컬럼: ["Draw Date", "Winning Numbers", "PB"]
    """
    print(f"Powerball 데이터 전처리 시작: {input_file}")
    
    # 데이터 로드
    df = pd.read_csv(input_file)
    print(f"원본 데이터 shape: {df.shape}")
    print(f"원본 컬럼: {list(df.columns)}")
    
    # Winning Numbers를 공백으로 분리하여 리스트로 변환
    df['Winning Numbers'] = df['Winning Numbers'].str.split()
    
    # 마지막 숫자를 PB 컬럼으로 분리
    df['PB'] = df['Winning Numbers'].str[-1]
    
    # Winning Numbers에서 마지막 숫자 제거 (앞의 5개만 남김)
    df['Winning Numbers'] = df['Winning Numbers'].str[:-1]
    
    # Winning Numbers를 다시 공백으로 구분된 문자열로 변환
    df['Winning Numbers'] = df['Winning Numbers'].str.join(' ')
    
    # Multiplier 컬럼 제거
    df = df.drop('Multiplier', axis=1)
    
    # 컬럼 순서 재정렬
    df = df[['Draw Date', 'Winning Numbers', 'PB']]
    
    print(f"전처리 후 데이터 shape: {df.shape}")
    print(f"전처리 후 컬럼: {list(df.columns)}")
    print(f"샘플 데이터:")
    print(df.head())
    
    # 백업 파일 생성
    df.to_csv(backup_file, index=False)
    print(f"백업 파일 생성: {backup_file}")
    
    # 전처리된 데이터 저장
    df.to_csv(output_file, index=False)
    print(f"전처리된 데이터 저장: {output_file}")
    
    return df

def preprocess_mega_millions_data(input_file, output_file, backup_file):
    """
    Mega Millions 데이터 전처리
    - Multiplier 컬럼 제거
    - 최종 컬럼: ["Draw Date", "Winning Numbers", "Mega Ball"]
    """
    print(f"\nMega Millions 데이터 전처리 시작: {input_file}")
    
    # 데이터 로드
    df = pd.read_csv(input_file)
    print(f"원본 데이터 shape: {df.shape}")
    print(f"원본 컬럼: {list(df.columns)}")
    
    # Multiplier 컬럼 제거
    df = df.drop('Multiplier', axis=1)
    
    # 컬럼 순서 재정렬
    df = df[['Draw Date', 'Winning Numbers', 'Mega Ball']]
    
    print(f"전처리 후 데이터 shape: {df.shape}")
    print(f"전처리 후 컬럼: {list(df.columns)}")
    print(f"샘플 데이터:")
    print(df.head())
    
    # 백업 파일 생성
    df.to_csv(backup_file, index=False)
    print(f"백업 파일 생성: {backup_file}")
    
    # 전처리된 데이터 저장
    df.to_csv(output_file, index=False)
    print(f"전처리된 데이터 저장: {output_file}")
    
    return df

def main():
    """메인 실행 함수"""
    # 데이터 디렉토리 경로
    data_dir = Path("data")
    
    # 파일 경로 정의
    powerball_input = data_dir / "powerball_result.csv"
    powerball_output = data_dir / "powerball_results_updated.csv"
    powerball_backup = data_dir / "powerball_results_backup.csv"
    
    mega_millions_input = data_dir / "mega_millions_result.csv"
    mega_millions_output = data_dir / "mega_millions_results_updated.csv"
    mega_millions_backup = data_dir / "mega_millions_results_backup.csv"
    
    # 파일 존재 확인
    if not powerball_input.exists():
        print(f"오류: Powerball 입력 파일이 존재하지 않습니다: {powerball_input}")
        return
    
    if not mega_millions_input.exists():
        print(f"오류: Mega Millions 입력 파일이 존재하지 않습니다: {mega_millions_input}")
        return
    
    try:
        # Powerball 데이터 전처리
        powerball_df = preprocess_powerball_data(
            powerball_input, 
            powerball_output, 
            powerball_backup
        )
        
        # Mega Millions 데이터 전처리
        mega_millions_df = preprocess_mega_millions_data(
            mega_millions_input, 
            mega_millions_output, 
            mega_millions_backup
        )
        
        print("\n=== 전처리 완료 ===")
        print(f"Powerball: {len(powerball_df)}개 행 처리 완료")
        print(f"Mega Millions: {len(mega_millions_df)}개 행 처리 완료")
        
        # 데이터 검증
        print("\n=== 데이터 검증 ===")
        
        # Powerball 검증
        print("Powerball 검증:")
        print(f"- 컬럼 수: {len(powerball_df.columns)} (예상: 3)")
        print(f"- 컬럼명: {list(powerball_df.columns)}")
        print(f"- Winning Numbers 샘플: {powerball_df['Winning Numbers'].iloc[0]}")
        print(f"- PB 샘플: {powerball_df['PB'].iloc[0]}")
        
        # Mega Millions 검증
        print("\nMega Millions 검증:")
        print(f"- 컬럼 수: {len(mega_millions_df.columns)} (예상: 3)")
        print(f"- 컬럼명: {list(mega_millions_df.columns)}")
        print(f"- Winning Numbers 샘플: {mega_millions_df['Winning Numbers'].iloc[0]}")
        print(f"- Mega Ball 샘플: {mega_millions_df['Mega Ball'].iloc[0]}")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        raise

if __name__ == "__main__":
    main()

