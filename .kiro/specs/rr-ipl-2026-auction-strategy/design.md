# Design Document

## Overview

The RR IPL 2026 Auction Strategy System is a comprehensive data science and optimization platform designed to analyze player performance, predict auction prices, simulate bidding scenarios, and recommend an optimal squad within budget constraints. The system integrates multiple data sources, applies machine learning models, performs Monte Carlo simulations, and uses mathematical optimization to deliver actionable auction strategies.

### Key Design Principles

1. **Data-Driven**: Every decision backed by empirical evidence from historical data
2. **Auditable**: Full transparency in calculations with component breakdowns
3. **Uncertainty-Aware**: Probabilistic predictions with confidence intervals, accounting for auction noise
4. **Cricket-Intelligent**: Domain expertise embedded in gap analysis and tactical boosts
5. **Optimization-First**: Mathematical rigor in squad selection
6. **Actionable**: Practical playbook for live auction execution
7. **Realistic Expectations**: Auction markets are inherently noisy; models focus on relative rankings and value identification rather than precise price prediction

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


### 3. Cricket Intelligence Component

**Purpose**: Analyze RR-specific gaps and calculate empirical tactical boosts.

**Inputs**:
- features_dataset.csv
- matches.csv (for venue filtering)
- Current RR squad data

**Outputs**:
- rr_gap_analysis.json: Identified gaps with priorities
- jaipur_multipliers.json: Empirical boost factors
- tactical_boosts.csv: Player-specific boosts

**Key Functions**:
- `analyze_rr_squad_gaps()`: Identify keeper, spinner, death bowler gaps
- `calculate_jaipur_multipliers()`: Empirical wicket rate / economy ratios
- `assign_role_priorities()`: Weight boosts based on gap criticality
- `apply_tactical_boosts()`: Adjust performance scores

**Interface**:
```python
class CricketIntelligence:
    def analyze_rr_squad_gaps(self, current_squad: List[Player]) -> GapAnalysis
    def calculate_jaipur_multipliers(self, matches_df: pd.DataFrame, stats_df: pd.DataFrame) -> Dict[str, float]
    def assign_role_priorities(self, gaps: GapAnalysis) -> Dict[str, float]
    def apply_tactical_boosts(self, df: pd.DataFrame, multipliers: Dict, priorities: Dict) -> pd.DataFrame
```

### 4. Market Intelligence Component

**Purpose**: Analyze auction trends, inflation, and bidding patterns.

**Inputs**:
- auction_summary.csv (2023-2025)
- bid_details.csv (2023-2025)

**Outputs**:
- inflation_analysis.json: YoY inflation by role
- bidding_patterns.json: Competition intensity, bid increments
- market_predictions_2026.csv: Predicted baseline prices

**Key Functions**:
- `analyze_price_inflation()`: Time-series regression per role
- `analyze_bidding_patterns()`: Competition distribution, inflation factors
- `predict_2026_prices()`: Extrapolate trends to 2026
- `identify_bidding_war_triggers()`: Characteristics causing aggressive bidding

**Interface**:
```python
class MarketIntelligence:
    def analyze_price_inflation(self, auction_df: pd.DataFrame) -> Dict[str, InflationModel]
    def analyze_bidding_patterns(self, bid_df: pd.DataFrame) -> BiddingPatterns
    def predict_2026_prices(self, inflation_models: Dict) -> pd.DataFrame
    def identify_bidding_war_triggers(self, bid_df: pd.DataFrame) -> List[str]
```

### 5. Valuation Component

**Purpose**: Predict FMV with uncertainty and calculate value indices.

**Inputs**:
- features_dataset.csv with tactical boosts
- auction_summary.csv (training data)

**Outputs**:
- fmv_predictions.csv: Mean, Std, Lower, Upper, Max Bid
- player_scorecards.json: Auditable component breakdowns
- value_rankings.csv: Sorted by risk-adjusted value

**Key Functions**:
- `train_bootstrap_ensemble()`: Train 50 XGBoost models
- `predict_fmv_with_uncertainty()`: Generate mean ± std predictions
- `calculate_value_index()`: Adjusted score / FMV
- `assess_player_risk()`: Injury, volatility, availability
- `generate_player_scorecard()`: Transparent breakdown

**Interface**:
```python
class ValuationEngine:
    def train_bootstrap_ensemble(self, X: pd.DataFrame, y: pd.Series, n_models: int = 50) -> List[XGBRegressor]
    def predict_fmv_with_uncertainty(self, models: List, X: pd.DataFrame) -> pd.DataFrame
    def calculate_value_index(self, df: pd.DataFrame) -> pd.DataFrame
    def assess_player_risk(self, df: pd.DataFrame) -> pd.DataFrame
    def generate_player_scorecard(self, player_id: int, df: pd.DataFrame) -> Dict
```

### 6. Simulation Component

**Purpose**: Run Monte Carlo simulations to estimate auction success probabilities.

**Inputs**:
- fmv_predictions.csv
- bidding_patterns.json

**Outputs**:
- simulation_results.csv: Success probabilities at different bids
- optimal_bids.csv: Recommended max bids (75-85% success)

**Key Functions**:
- `run_monte_carlo_simulation()`: 10,000 runs per player
- `simulate_single_auction()`: Sample price, competitors, inflation
- `calculate_success_probability()`: Win rate at given max bid
- `find_optimal_bid()`: Bid level with 75-85% success

**Interface**:
```python
class AuctionSimulator:
    def run_monte_carlo_simulation(self, player: Player, max_bid: float, n_sims: int = 10000) -> SimulationResult
    def simulate_single_auction(self, player: Player, bidding_patterns: BiddingPatterns) -> float
    def calculate_success_probability(self, results: List[float], max_bid: float) -> float
    def find_optimal_bid(self, player: Player, target_prob: float = 0.80) -> float
```

### 7. Optimization Component

**Purpose**: Select optimal squad using MILP with constraints.

**Inputs**:
- value_rankings.csv
- optimal_bids.csv
- Constraints (budget, player count, nationality, roles)

**Outputs**:
- optimized_squad_aggressive.json
- optimized_squad_balanced.json
- optimized_squad_conservative.json
- sensitivity_analysis.json

**Key Functions**:
- `formulate_milp_problem()`: Define objective, variables, constraints
- `solve_optimization()`: Use PuLP solver
- `generate_scenario_squads()`: Aggressive, Balanced, Conservative
- `perform_sensitivity_analysis()`: Test robustness

**Interface**:
```python
class SquadOptimizer:
    def formulate_milp_problem(self, players_df: pd.DataFrame, constraints: Constraints) -> LpProblem
    def solve_optimization(self, problem: LpProblem) -> OptimizationResult
    def generate_scenario_squads(self, players_df: pd.DataFrame) -> Dict[str, Squad]
    def perform_sensitivity_analysis(self, base_solution: Squad, players_df: pd.DataFrame) -> SensitivityReport
```

### 8. Output Component

**Purpose**: Generate strategy document, visualizations, and playbook.

**Inputs**:
- All analysis results
- Optimized squads
- Player scorecards

**Outputs**:
- RR_IPL_2026_Strategy.pdf
- auction_playbook.pdf
- visualizations/ (10+ charts)

**Key Functions**:
- `generate_strategy_pdf()`: Compile all sections
- `create_visualizations()`: Charts, graphs, tables
- `generate_auction_playbook()`: Priority matrix, decision trees
- `create_player_justifications()`: Detailed explanations

**Interface**:
```python
class OutputGenerator:
    def generate_strategy_pdf(self, data: StrategyData) -> str
    def create_visualizations(self, data: StrategyData) -> Dict[str, Figure]
    def generate_auction_playbook(self, squad: Squad, players_df: pd.DataFrame) -> str
    def create_player_justifications(self, squad: Squad, players_df: pd.DataFrame) -> List[str]
```

## Data Models

### Player Model
```python
@dataclass
class Player:
    player_id: int
    player_name: str
    role: str  # Batter, Bowler, All-Rounder, Wicket-Keeper
    nationality: str  # Indian, Overseas
    age: int
    bowling_type: str  # Leg-Break, Off-Break, Fast, Medium, etc.
    batting_hand: str  # R, L
    is_wicket_keeper: bool
    base_price: float  # Crores
    
    # Performance Features
    batting_score: float
    bowling_score: float
    fielding_score: float
    recent_form_score: float
    base_performance_score: float
    
    # Tactical Adjustments
    jaipur_boost: float
    role_priority_boost: float
    indian_quota_boost: float
    adjusted_performance_score: float
    
    # Valuation
    fmv_mean: float
    fmv_std: float
    fmv_lower: float
    fmv_upper: float
    max_bid_recommended: float
    value_index: float
    
    # Risk
    injury_risk: float
    form_volatility: float
    availability_score: float
    overall_risk: float
    risk_adjusted_value: float
    
    # Simulation
    success_probability: Dict[float, float]  # max_bid -> probability
    optimal_bid: float
```

### Squad Model
```python
@dataclass
class Squad:
    scenario: str  # Aggressive, Balanced, Conservative
    players: List[Player]
    total_cost: float
    total_value: float
    avg_risk: float
    role_distribution: Dict[str, int]
    nationality_distribution: Dict[str, int]
    batting_depth: List[Player]
    bowling_variety: Dict[str, List[Player]]
    gaps_filled: List[str]
```

### Constraint Model
```python
@dataclass
class Constraints:
    budget: float = 16.05  # Crores
    min_players: int = 2
    max_players: int = 9
    max_overseas: int = 1
    min_keepers: int = 1
    min_spinners: int = 1
    min_death_bowlers: int = 1  # Soft constraint
```

## Error Handling

### Data Quality Issues
- **Missing Values**: Impute with role-specific means or flag for manual review
- **Duplicates**: Use fuzzy matching (90% threshold) and consolidate
- **Outliers**: Flag extreme values (>3 std dev) for validation
- **Inconsistent Names**: Normalize using string similarity algorithms

### Model Failures
- **Low R² (<0.60) or High MAE (>₹2.0 Cr)**: Flag low-explainability, require human review for max bids exceeding configured threshold, prioritize auction-simulation-based adjustments over model predictions
- **Convergence Issues**: Adjust learning rate, increase iterations
- **Overfitting**: Apply regularization, reduce max_depth
- **Underfitting**: Add more features, increase model complexity
- **Resource Contention**: Ensure GPU training runs exclusively without concurrent CPU-heavy jobs

### Optimization Failures
- **Infeasible Solution**: Relax soft constraints, adjust budget
- **Numerical Instability**: Scale variables, adjust solver tolerance
- **Local Optimum**: Use multiple random starts, try different solvers
- **Timeout**: Reduce problem size, use heuristics

### Simulation Issues
- **Non-Convergence**: Increase simulation runs (>10,000)
- **Extreme Probabilities**: Validate input distributions
- **Computational Time**: Parallelize simulations, use sampling

## Testing Strategy

### Unit Tests
- Test each component function independently
- Mock dependencies with test data
- Validate outputs against expected results
- Coverage target: >80%

### Integration Tests
- Test end-to-end pipeline with sample data
- Verify data flows correctly between components
- Check constraint satisfaction in optimization
- Validate PDF generation

### Validation Tests
- Cross-validate ML models (5-fold)
- Compare predictions with actual 2025 auction prices
- Verify empirical multipliers with domain experts
- Test optimization with known optimal solutions

### Performance Tests
- Measure execution time for each component
- Ensure Monte Carlo simulations complete in <5 minutes per player
- Optimize bottlenecks (vectorization, caching)
- Target: Full pipeline <30 minutes

### Edge Case Tests
- Empty datasets
- All players exceed budget
- No players meet role requirements
- Extreme FMV predictions
- Zero competition scenarios

## Deployment Considerations

### Environment Setup
- Python 3.9+
- Jupyter Notebook environment (primary development interface)
- GPU acceleration enabled for XGBoost (CUDA support)
- Required libraries: pandas, numpy, scikit-learn, xgboost[gpu], pulp, matplotlib, seaborn, reportlab, openpyxl, PyPDF2
- Data directory structure
- Configuration files
- Extensions: Jupyter notebook support, Excel reader (openpyxl)

### Execution Flow
1. Run data integration
2. Run feature engineering
3. Run cricket intelligence analysis
4. Run market intelligence analysis
5. Train valuation models
6. Run Monte Carlo simulations
7. Run optimization
8. Generate outputs

### Configuration Management
- config.yaml: Hyperparameters, thresholds, paths, **top_N** (default: 30 for heavy computations), **max_bid_review_threshold** (for low-explainability models)
- constraints.json: Budget, player counts, role requirements
- logging.conf: Logging levels, output formats

**Example config.yaml**:
```yaml
computation:
  top_N: 30  # Run heavy computations for top 30 candidates
  bootstrap_models: 50
  monte_carlo_runs: 10000
  
model:
  min_r2: 0.60
  max_mae: 2.0  # Crores
  max_rmse: 3.0  # Crores
  max_bid_review_threshold: 5.0  # Crores - require human review if model uncertain
  
gpu:
  enabled: true
  exclusive_training: true  # No concurrent CPU-heavy jobs during GPU training
  
optimization:
  budget: 16.05  # Crores
  min_players: 2
  max_players: 9
  max_overseas: 1
```

### Output Management
- results/ directory: All intermediate outputs
- reports/ directory: Final PDFs and visualizations
- logs/ directory: Execution logs
- models/ directory: Saved ML models

## Performance Optimization

### Data Processing
- Use pandas vectorized operations
- Avoid loops where possible
- Cache intermediate results
- Use efficient data types (int32 vs int64)

### ML Training
- **Use GPU acceleration** (XGBoost tree_method='gpu_hist' for 10-50x speedup)
- **GPU/CPU scheduling**: Use GPU for XGBoost training ONLY; run bootstrap sampling and preprocessing in parallel on CPU cores but avoid launching CPU-heavy jobs concurrently with GPU training to prevent resource contention
- Parallelize bootstrap training across CPU cores (joblib n_jobs=-1) for non-GPU tasks
- Early stopping to prevent overtraining
- Feature selection to reduce dimensionality
- Monitor GPU memory usage and batch size accordingly
- **Top-N optimization**: By default, run heavy computations (bootstrap + Monte Carlo) for top_N = 30 candidates; configurable in config.yaml

### Simulation
- Parallelize Monte Carlo runs (multiprocessing)
- Use numpy random generators (faster than Python random)
- Vectorize probability calculations
- Cache bidding pattern distributions

### Optimization
- Use sparse matrices for large problems
- Warm-start solver with heuristic solutions
- Set solver time limits
- Use commercial solvers (Gurobi, CPLEX) if available

## Security and Privacy

### Data Protection
- No PII in outputs (only player names, public stats)
- Secure file handling (no hardcoded paths)
- Input validation to prevent injection attacks

### Model Security
- Validate all user inputs
- Sanitize file paths
- Use safe deserialization (pickle alternatives)

### Output Security
- Watermark PDFs with timestamp
- Version control for reproducibility
- Audit trail of all decisions

## Scalability

### Horizontal Scaling
- Parallelize player-level computations
- Distribute Monte Carlo simulations across cores
- Use cloud computing for large-scale runs

### Vertical Scaling
- Optimize memory usage (chunking large datasets)
- Use efficient algorithms (O(n log n) vs O(n²))
- Profile code to identify bottlenecks

### Future Enhancements
- Real-time auction tracking integration
- Live bid recommendation system
- Multi-team optimization (game theory)
- Historical performance tracking across seasons
