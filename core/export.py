"""
Export predictions to app-ready JSON format with metadata
"""

import json
import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List


def export_predictions(game_name: str, candidates: List[Dict[str, Any]], 
                      meta: Dict[str, Any], out_dir: str = "artifacts") -> None:
    """
    Export predictions to JSON format with metadata for reproducibility.
    
    Args:
        game_name: Game name ('powerball' or 'megamillions')
        candidates: List of candidate combinations with scores
        meta: Metadata dictionary with config_hash, seed, upto_draw_id
        out_dir: Output directory for artifacts
    """
    # Create timestamp-based directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(out_dir) / game_name / "runs" / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare results in app-ready format
    results = []
    for candidate in candidates:
        result = {
            "numbers": candidate['white_numbers'],
            "bonus": candidate['bonus_number'],
            "ensemble_score": candidate['total_score']
        }
        results.append(result)
    
    # Create main prediction JSON
    prediction_data = {
        "game": game_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": meta['config_hash'],
        "upto_draw_id": meta['upto_draw_id'],
        "seed": meta['seed'],
        "results": results
    }
    
    # Atomic write for topN.json
    topn_file = run_dir / "topN.json"
    _atomic_write_json(topn_file, prediction_data)
    
    # Create run metadata JSON
    run_meta = {
        "game": game_name,
        "timestamp": timestamp,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": meta['config_hash'],
        "upto_draw_id": meta['upto_draw_id'],
        "seed": meta['seed'],
        "row_count": meta['row_count'],
        "total_candidates": len(candidates),
        "config_file": meta['config_file'],
        "bonus_diversity": meta.get('bonus_diversity', {})
    }
    
    meta_file = run_dir / "run_meta.json"
    _atomic_write_json(meta_file, run_meta)
    
    print(f"[Export] Saved predictions to {topn_file}")
    print(f"[Export] Saved metadata to {meta_file}")
    print(f"[Export] Generated {len(candidates)} candidate combinations")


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


def print_export_summary(game_name: str, candidates: List[Dict[str, Any]], 
                       meta: Dict[str, Any]) -> None:
    """
    Print summary of export operation.
    
    Args:
        game_name: Game name
        candidates: Candidate combinations
        meta: Metadata dictionary
    """
    print(f"[Export] {game_name.upper()} export summary:")
    print(f"  - Config hash: {meta['config_hash'][:16]}...")
    print(f"  - Up to draw: {meta['upto_draw_id']}")
    print(f"  - Seed: {meta['seed']}")
    print(f"  - Data rows: {meta['row_count']}")
    print(f"  - Candidates: {len(candidates)}")
    print()
