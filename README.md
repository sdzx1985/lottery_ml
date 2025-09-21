# Lottery ML Prediction System

A machine learning-based lottery number prediction system for Powerball and Mega Millions games.

## 🎯 Project Overview

This project implements a comprehensive ML-lite approach to lottery number prediction using:
- **Historical frequency analysis** with exponential decay
- **Recency scoring** based on gap analysis
- **Monte Carlo simulation** for unbiased number generation
- **Ensemble learning** combining ML and simulation results
- **Combinatorial optimization** for candidate generation

## 📁 Project Structure

```
lottery_ml/
├── main.py                 # Main entry point
├── blueprint.md           # Project vision and roadmap
├── core/                  # Core prediction modules
│   ├── __init__.py
│   ├── predict.py         # Main prediction pipeline
│   ├── features.py        # Feature engineering
│   ├── scoring.py         # ML-lite scoring
│   ├── simulate.py        # Monte Carlo simulation
│   ├── ensemble.py        # Ensemble learning
│   ├── export.py          # Artifact export
│   └── utils.py           # Utilities and validation
├── config/                # Configuration files
│   ├── powerball.yml      # Powerball game config
│   ├── megamillions.yml   # Mega Millions game config
│   └── rules.yml          # Historical game rules
├── data/                  # Data files
│   ├── powerball_results_updated.csv
│   ├── mega_millions_results_updated.csv
│   └── *_backup.csv       # Backup files
└── artifacts/              # Generated predictions
    ├── powerball/runs/
    └── megamillions/runs/
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pandas
- numpy
- pyyaml

### Installation
```bash
# Clone the repository
git clone https://github.com/sdzx1985/lottery_ml.git
cd lottery_ml

# Install dependencies
pip install pandas numpy pyyaml
```

### Usage

#### Run Prediction Pipeline
```bash
# Predict Powerball numbers
python main.py predict powerball

# Predict Mega Millions numbers
python main.py predict megamillions
```

#### Validate Data
```bash
# Validate all datasets
python main.py
```

## 📊 Features

### Phase 1 - Core Prediction Engine ✅

#### 1. **Feature Engineering**
- **Raw Frequency**: Simple count of number occurrences
- **Decayed Frequency**: Exponentially weighted frequency based on recency
- **Recency Score**: Gap-based scoring using `1 - exp(-beta * gap)`

#### 2. **ML-lite Scoring**
- Weighted combination of normalized features
- Formula: `ml_score = w_freq * norm(freq_raw) + w_decayed * norm(freq_decayed) + w_recency * (1 - norm(recency_score))`

#### 3. **Monte Carlo Simulation**
- Large-scale random number generation (2M samples)
- Vectorized NumPy implementation
- Unbiased histogram generation

#### 4. **Ensemble Learning**
- Combines ML scores and simulation frequencies
- Formula: `ensemble = α * ml_norm + (1 - α) * sim_norm`
- Configurable alpha parameter (default: 0.60)

#### 5. **Candidate Generation**
- Top-N white and bonus number selection
- All possible combinations generation
- Combination scoring and ranking

#### 6. **Artifact Export**
- App-ready JSON format
- Reproducibility metadata (config hash, seed, upto_draw_id)
- Atomic file writing with timestamps

### Historical Rule Validation
- Date-based rule changes for both games
- Powerball: 2009-2015 rule changes
- Mega Millions: 2002-2017 rule changes

## 📈 Output Format

### Prediction JSON
```json
{
  "game": "powerball",
  "generated_at": "2025-09-21T20:13:48.384245+00:00",
  "config_hash": "78f792c191b6151d795985c0b69e0160f90d0bcfc3b1532474753e40ea7057b5",
  "upto_draw_id": "POWERBALL-2025-09-20-001",
  "seed": 42,
  "results": [
    {
      "numbers": [21, 23, 32, 39, 40],
      "bonus": 24,
      "ensemble_score": 1.6200
    }
  ]
}
```

## ⚙️ Configuration

### Game Configuration (`config/powerball.yml`)
```yaml
game: powerball
numbers_range: [1, 69]
bonus_range: [1, 26]
ml:
  decay_alpha: 0.985
  recency_beta: 0.05
  weights:
    w_freq: 0.50
    w_decayed: 0.35
    w_recency: 0.15
ensemble:
  alpha: 0.60
candidate:
  top_white: 25
  top_bonus: 10
  topN: 100
simulate:
  dev_samples: 2000000
  batch_size: 250000
  seed: 42
```

## 🏷️ Version Tags

- **v1.0-phase1**: Phase 1 Complete - Core prediction engine with ML-lite, simulation, ensemble, and artifact export

## 🔮 Roadmap

### Phase 2 - Operations & Backtesting
- [ ] Production mode simulation
- [ ] Historical backtesting framework
- [ ] Performance metrics and validation
- [ ] Automated testing pipeline

### Phase 3 - Advanced Features
- [ ] Multi-game support expansion
- [ ] Advanced ML models
- [ ] Real-time data integration
- [ ] Web API development

## 📝 Development Notes

- All parameters are configurable via YAML files
- No hardcoded values in the codebase
- Extensive logging and progress tracking
- Atomic file operations for data integrity
- Comprehensive error handling

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This is an educational project for machine learning experimentation. Lottery games are games of chance, and this system does not guarantee winning numbers. Please play responsibly.
