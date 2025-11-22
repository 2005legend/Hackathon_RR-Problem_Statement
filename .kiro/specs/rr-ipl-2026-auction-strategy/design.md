# Design Document

## Overview

The RR IPL 2026 Auction Strategy System is a comprehensive data science and optimization platform designed to analyze player performance, predict auction prices, simulate bidding scenarios, and recommend an optimal squad within budget constraints. The system integrates multiple data sources, applies machine learning models, performs Monte Carlo simulations, and uses mathematical optimization to deliver actionable auction strategies.

### Key Design Principles

1. **Data-Driven**: Every decision backed by empirical evidence from historical data
2. **Auditable**: Full transparency in calculations with component breakdowns
3. **Uncertainty-Aware**: Probabilistic predictions with confidence intervals
4. **Cricket-Intelligent**: Domain expertise embedded in gap analysis and tactical boosts
5. **Optimization-First**: Mathematical rigor in squad selection
6. **Actionable**: Practical playbook for live auction execution

### System Architecture

The system follows a pipeline architecture with six major stages:

```
Data Layer → Feature Engineering → Intelligence Layer → Valuation Layer → Simulation Layer → Optimization Layer → Output Layer
```

## Architecture

### High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT LAYER                              │
├─────────────────────────────────────────────────────────────────┤
│  CSV Files  │  Excel File  │  PDF Instructions  │  External Data │
│  (7 files)  │  (336 players)│  (Constraints)    │  (Calendar)   │
└──────┬──────────────┬────────────────┬──────────────────┬───────┘
       │              │                │                  │
       v              v                v                  v
┌─────────────────────────────────────────────────────────────────┐
│                    DATA INTEGRATION MODULE                       │
├─────────────────────────────────────────────────────────────────┤
│  • Data Loading  • Cleaning  • Merging  • Validation           │
│  • Master Dataset Creation  • Quality Report Generation         │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│                 FEATURE ENGINEERING MODULE                       │
├─────────────────────────────────────────────────────────────────┤
│  • Performance Metrics  • Phase Analysis  • Consistency Scores  │
│  • Recent Form Weighting  • Role Classification                 │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│              CRICKET INTELLIGENCE MODULE                         │
├─────────────────────────────────────────────────────────────────┤
│  • RR Gap Analysis  • Jaipur Pitch Analysis (Empirical)        │
│  • Role Prioritization  • Tactical Boost Calculation           │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│               MARKET INTELLIGENCE MODULE                         │
├─────────────────────────────────────────────────────────────────┤
│  • Price Inflation Analysis  • Bidding Pattern Analysis        │
│  • Competition Intensity Modeling  • Market Dynamics           │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│                  VALUATION MODULE                                │
├─────────────────────────────────────────────────────────────────┤
│  • ML Model Training (Bootstrap XGBoost)                        │
│  • FMV Prediction with Uncertainty  • Value Index Calculation  │
│  • Risk Assessment  • Auditable Scoring                         │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│                 SIMULATION MODULE                                │
├─────────────────────────────────────────────────────────────────┤
│  • Monte Carlo Auction Simulation (10,000 runs)                │
│  • Success Probability Calculation  • Optimal Bid Finding      │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│                 OPTIMIZATION MODULE                              │
├─────────────────────────────────────────────────────────────────┤
│  • MILP Formulation  • Constraint Management                   │
│  • Multi-Scenario Generation  • Sensitivity Analysis           │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               v
┌─────────────────────────────────────────────────────────────────┐
│                    OUTPUT MODULE                                 │
├─────────────────────────────────────────────────────────────────┤
│  • Strategy PDF Generation  • Visualization Creation           │
│  • Auction Playbook  • Player Scorecards  • Reports            │
└─────────────────────────────────────────────────────────────────┘
```

## Components and Interfaces

### 1. Data Integration Component

**Purpose**: Load, clean, merge, and validate all input data sources.

**Inputs**:
- CSV files: players.csv, auction_summary.csv, bid_details.csv, player_match_stats.csv, matches.csv, competitions.csv, player_competition_team_mapping.csv
- Excel file: Player List.xlsx
- PDF file: Instructions.pdf

**Outputs**:
- master_dataset.csv: Unified player dataset
- data_quality_report.json: Completeness, duplicates, outliers

**Key Functions**:
- `load_all_data()`: Load all CSV/Excel files into pandas DataFrames
- `clean_data()`: Handle missing values, remove duplicates, fix data types
- `merge_datasets()`: Join datasets on player_id with fuzzy matching
- `validate_data()`: Check integrity, flag anomalies
- `generate_quality_report()`: Create data quality metrics

**Interface**:
```python
class DataIntegrator:
    def load_all_data(self, data_dir: str) -> Dict[str, pd.DataFrame]
    def clean_data(self, dfs: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]
    def merge_datasets(self, dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame
    def validate_data(self, master_df: pd.DataFrame) -> ValidationReport
    def generate_quality_report(self, master_df: pd.DataFrame) -> Dict
```

### 2. Feature Engineering Component

**Purpose**: Transform raw data into meaningful features for analysis and modeling.

**Inputs**:
- master_dataset.csv

**Outputs**:
- features_dataset.csv: Dataset with engineered features
- feature_definitions.json: Metadata about each feature

**Key Functions**:
- `calculate_batting_features()`: SR by phase, boundary %, consistency
- `calculate_bowling_features()`: Economy by phase, dot %, wickets/over
- `calculate_fielding_features()`: Catches/match, success rate
- `calculate_recent_form()`: Weighted performance (3x for 2024-25)
- `calculate_base_performance_score()`: Weighted combination of components

**Interface**:
```python
class FeatureEngineer:
    def calculate_batting_features(self, df: pd.DataFrame) -> pd.DataFrame
    def calculate_bowling_features(self, df: pd.DataFrame) -> pd.DataFrame
    def calculate_fielding_features(self, df: pd.DataFrame) -> pd.DataFrame
    def calculate_recent_form(self, df: pd.DataFrame, weight: float = 3.0) -> pd.DataFrame
    def calculate_base_performance_score(self, df: pd.DataFrame) -> pd.DataFrame
```

