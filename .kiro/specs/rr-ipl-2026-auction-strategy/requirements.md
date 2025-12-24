# Requirements Document

## Introduction

This document outlines the requirements for building a comprehensive, data-driven auction strategy system for Rajasthan Royals (RR) IPL 2026 player acquisition. The system must analyze historical data, predict player valuations, simulate auction scenarios, and recommend an optimal squad of 2-9 players within a ₹16.05 Crore budget constraint, with a maximum of 1 overseas player.

## Glossary

- **System**: The RR IPL 2026 Auction Strategy System
- **FMV**: Fair Market Value - predicted auction price for a player
- **Value Index**: Performance score divided by FMV, indicating value-for-money
- **Tactical Boost**: Empirically calculated performance multiplier based on venue/role fit
- **Monte Carlo Simulation**: Statistical method using 10,000+ random samples to predict auction outcomes
- **MILP**: Mixed-Integer Linear Programming optimization technique
- **Risk Score**: Composite metric (0-1) combining injury risk, form volatility, and availability
- **Jaipur Multiplier**: Empirical performance ratio (Jaipur stats / Overall stats)
- **Bootstrap Ensemble**: 50 ML models trained on random samples for uncertainty quantification
- **Auction Playbook**: Strategic document with max bids, priorities, and fallback options

## Requirements

### Requirement 1: Data Integration and Preparation

**User Story:** As a data analyst, I want to integrate all available data sources into a unified dataset, so that I can perform comprehensive analysis without data inconsistencies.

#### Acceptance Criteria

1. WHEN the System processes input CSV files (players.csv, auction_summary.csv, bid_details.csv, player_match_stats.csv, matches.csv, competitions.csv, player_competition_team_mapping.csv), THE System SHALL merge them into a single master dataset using player_id as the primary key.

2. WHEN the System encounters missing values in performance metrics, THE System SHALL apply domain-appropriate imputation (mean for continuous variables, mode for categorical, zero for counting stats with no data).

3. WHEN the System detects duplicate player records across datasets, THE System SHALL perform fuzzy name matching with 90% similarity threshold and consolidate records.

4. WHEN the System loads the Player List Excel file, THE System SHALL extract all 336 players with their base prices and category (Indian/Overseas).

5. WHEN the System completes data integration, THE System SHALL generate a data quality report showing completeness percentage, duplicate count, and outlier flags for each dataset.

### Requirement 2: Feature Engineering and Performance Scoring

**User Story:** As a cricket analyst, I want detailed performance metrics calculated for each player, so that I can objectively compare players across different roles and formats.

#### Acceptance Criteria

1. WHEN the System calculates batting features, THE System SHALL compute strike rate by phase (powerplay overs 1-6, middle overs 7-15, death overs 16-20), boundary percentage, consistency score (coefficient of variation), and match impact score.

2. WHEN the System calculates bowling features, THE System SHALL compute economy rate by phase, wicket-taking ability (wickets per over), dot ball percentage, and death overs economy rate.

3. WHEN the System calculates fielding features, THE System SHALL compute catches per match, catch success rate, and stumping efficiency for wicket-keepers.

4. WHEN the System computes recent form, THE System SHALL weight matches from 2024-2025 season three times higher than earlier matches.

5. WHEN the System generates the base performance score, THE System SHALL combine batting component (35%), bowling component (30%), fielding component (15%), and recent form component (20%) into a normalized 0-100 scale score.

### Requirement 3: RR-Specific Cricket Intelligence Analysis

**User Story:** As an RR team strategist, I want to identify specific squad gaps and venue advantages, so that I can prioritize player acquisitions that address our weaknesses.

#### Acceptance Criteria

1. WHEN the System analyzes the current RR squad, THE System SHALL identify that only Dhruv Jurel is available as wicket-keeper and flag this as a CRITICAL gap requiring Indian keeper acquisition.

2. WHEN the System analyzes spin bowling depth, THE System SHALL identify that only Ravindra Jadeja remains after Hasaranga and Theekshana releases and flag this as a CRITICAL gap requiring Indian spinner acquisition.

3. WHEN the System analyzes middle-order stability, THE System SHALL identify heavy reliance on Riyan Parag and Shimron Hetmyer and flag this as a HIGH priority gap requiring Indian middle-order stabilizer.

4. WHEN the System analyzes death bowling, THE System SHALL identify over-dependence on injury-prone Jofra Archer and flag this as a HIGH priority gap requiring Indian death bowler.

5. WHEN the System completes gap analysis, THE System SHALL generate a priority matrix assigning weight boosts: Keeper +10%, Leg-Spinner +12%, Off-Spinner +8%, Death Bowler +12%, Middle-Order +8%.

### Requirement 4: Empirical Tactical Boost Calculation

**User Story:** As a data scientist, I want to calculate venue-specific performance advantages using actual match data, so that tactical boosts are evidence-based rather than assumed.

#### Acceptance Criteria

1. WHEN the System calculates Jaipur pitch advantage for leg-spinners, THE System SHALL filter matches at Sawai Mansingh Stadium, compute wickets per 1000 balls for leg-spinners at Jaipur, compute wickets per 1000 balls for leg-spinners overall, and calculate the empirical multiplier as the ratio.

2. WHEN the System calculates Jaipur pitch advantage for off-spinners, THE System SHALL apply the same methodology as leg-spinners and generate a separate empirical multiplier.

3. WHEN the System calculates Jaipur pitch advantage for pace bowlers, THE System SHALL compute economy rate ratios (Jaipur vs Overall) and generate an empirical multiplier.

4. WHEN the System calculates death bowling advantage at Jaipur, THE System SHALL filter overs 16-20, compute economy rates at Jaipur vs overall, and generate an empirical multiplier.

5. WHEN the System completes tactical boost calculations, THE System SHALL generate a table showing role, Jaipur performance metric, overall performance metric, empirical multiplier, and percentage boost for each bowling type.

### Requirement 5: Auction Market Intelligence and Price Inflation Analysis

**User Story:** As an auction strategist, I want to understand historical price trends and inflation patterns, so that I can predict realistic 2026 auction prices.

#### Acceptance Criteria

1. WHEN the System analyzes auction price inflation, THE System SHALL extract auction_summary data from 2023, 2024, and 2025, group by role (Batter, Bowler, All-Rounder, Wicket-Keeper), and fit a linear regression model (Price ~ Year) for each role.

2. WHEN the System calculates year-over-year inflation, THE System SHALL compute the slope coefficient from the regression model, divide by mean price, multiply by 100 to get percentage inflation, and generate predictions for 2026 baseline prices.

3. WHEN the System analyzes bidding patterns from bid_details.csv, THE System SHALL calculate average number of competing teams per player using Poisson distribution fitting, compute bid increment patterns, and calculate final price to base price ratios.

4. WHEN the System identifies bidding war triggers, THE System SHALL analyze players with 5+ competing teams, extract common characteristics (recent form, role scarcity, nationality), and generate bidding war probability scores.

5. WHEN the System completes market intelligence analysis, THE System SHALL generate a report showing role-wise inflation rates, predicted 2026 prices, competition intensity metrics, and bidding war risk factors.

### Requirement 6: Fair Market Value Prediction with Uncertainty Quantification

**User Story:** As a machine learning engineer, I want to predict player auction prices with confidence intervals, so that we can set conservative max bid thresholds accounting for uncertainty.

#### Acceptance Criteria

1. WHEN the System trains the FMV prediction model, THE System SHALL create 50 bootstrap samples from the training data (auction_summary 2023-2025), train one XGBoost model per sample with hyperparameters (n_estimators=100, max_depth=5, learning_rate=0.1, tree_method='gpu_hist' for GPU acceleration), store all 50 models, and schedule GPU training exclusively (no concurrent CPU-heavy jobs) to prevent resource contention, while using CPU cores for bootstrap sampling and preprocessing in parallel.

2. WHEN the System predicts FMV for a player, THE System SHALL generate 50 predictions (one per model), calculate mean as FMV_Mean, calculate standard deviation as FMV_Std, compute FMV_Lower = Mean - 1.5×Std, and compute FMV_Upper = Mean + 1.5×Std.

3. WHEN the System sets max bid recommendations, THE System SHALL use FMV_Upper as the conservative max bid threshold to account for auction volatility and uncertainty.

4. WHEN the System validates the FMV model, THE System SHALL perform 5-fold cross-validation, compute R² score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE), and ensure R² > 0.60 for acceptable predictive performance given auction noise and uncertainty, and IF R² < 0.60 OR MAE > ₹2.0 Cr, THE System SHALL flag low-explainability and require human review for any recommended max bid exceeding the configured threshold, with auction-simulation-based max-bid adjustments taking precedence over model predictions.

5. WHEN the System generates FMV predictions, THE System SHALL create a table for each player showing FMV_Mean, FMV_Std, 95% confidence interval (Lower, Upper), recommended max bid, and prediction confidence score.

### Requirement 7: Player Value Index and Auditable Scoring

**User Story:** As a judge reviewing the submission, I want to see transparent component breakdowns for every player's score, so that I can verify the methodology and trace calculations.

#### Acceptance Criteria

1. WHEN the System calculates the base performance score, THE System SHALL compute batting_component (0-100), bowling_component (0-100), fielding_component (0-100), recent_form_component (0-100), and combine using weights (0.35, 0.30, 0.15, 0.20) to generate base_performance_score.

2. WHEN the System applies tactical adjustments, THE System SHALL add jaipur_pitch_boost (empirical multiplier), role_priority_boost (based on RR gaps), and indian_quota_boost (regulatory advantage), and calculate adjusted_performance_score = base_score × (1 + total_boost).

3. WHEN the System calculates the value index, THE System SHALL divide adjusted_performance_score by FMV_Mean to generate value_index metric.

4. WHEN the System applies risk adjustment, THE System SHALL multiply value_index by (1 - overall_risk_score) to generate risk_adjusted_value as the final ranking metric.

5. WHEN the System generates player scorecards, THE System SHALL create a table for each player showing all component scores, all boost factors, FMV statistics, risk scores, value index, and risk-adjusted value with full transparency for audit purposes.

### Requirement 8: Risk Assessment and Scoring

**User Story:** As a risk analyst, I want quantified risk scores for injury, form volatility, and availability, so that we can avoid high-risk acquisitions.

#### Acceptance Criteria

1. WHEN the System calculates injury risk, THE System SHALL count total matches available in player's active period, count matches actually played, compute injury_frequency = matches_missed / total_matches, weight recent injuries (last 2 years) twice as heavily, and generate injury_risk_score capped at 1.0.

2. WHEN the System calculates form volatility, THE System SHALL compute standard deviation of recent performance scores, divide by mean performance, and generate form_volatility_score where <0.3 is consistent, 0.3-0.6 is moderate, >0.6 is unpredictable.

3. WHEN the System calculates availability score for Indian players, THE System SHALL assume 95% availability due to minimal international conflicts and apply 5% penalty.

4. WHEN the System calculates availability score for overseas players, THE System SHALL identify IPL 2026 season dates (March-May, ~60 days), calculate overlap with international tournaments (Champions Trophy, bilateral series), compute availability_score = 1 - (overlap_days / 60), and apply 15% penalty per unavailable day to FMV.

5. WHEN the System generates overall risk score, THE System SHALL combine injury_risk (40%), form_volatility (30%), availability_risk (20%), and age_risk for players >35 years (10%) into a composite 0-1 risk score.

### Requirement 9: Monte Carlo Auction Simulation

**User Story:** As an auction strategist, I want to simulate thousands of auction scenarios, so that I can estimate the probability of acquiring each player at different bid levels.

#### Acceptance Criteria

1. WHEN the System runs Monte Carlo simulation for a player, THE System SHALL execute 10,000 independent simulation runs per player, and BY DEFAULT the System SHALL run heavy computations (bootstrap training and Monte Carlo simulations) for the top_N = 30 candidates ranked by preliminary value index, where top_N is configurable in config.yaml to balance computational cost with coverage.

2. WHEN the System simulates each auction scenario, THE System SHALL sample market price from the player's FMV normal distribution (mean=FMV_Mean, std=FMV_Std), sample number of competing teams from Poisson distribution (λ=1.5 learned from bid_details), and if competitors exist, inflate price by final_price = market_price × (1 + 0.15 × n_competitors).

3. WHEN the System evaluates bid success, THE System SHALL check if final_price <= max_bid, increment success_count if true, and record final_price for winning scenarios.

4. WHEN the System completes 10,000 simulations, THE System SHALL calculate success_probability = success_count / 10,000, compute average_winning_price from successful bids, and compute median_winning_price.

5. WHEN the System generates auction probability tables, THE System SHALL test multiple max bid levels (FMV_Mean, FMV_Upper, FMV_Upper×1.2), show success probability for each level, show average winning price, and recommend optimal bid level where success probability is 75-85%.

### Requirement 10: Squad Optimization with Constraints

**User Story:** As an optimization engineer, I want to select the optimal 2-9 players maximizing team value while satisfying all budget and regulatory constraints, so that we get the best possible squad.

#### Acceptance Criteria

1. WHEN the System formulates the optimization problem, THE System SHALL define binary decision variables x[player] for each of 336 available players, set objective function to maximize sum of (risk_adjusted_value[player] × x[player]), and use Mixed-Integer Linear Programming (MILP) solver.

2. WHEN the System applies budget constraint, THE System SHALL ensure sum of (max_bid[player] × x[player]) <= 16.05 Crores.

3. WHEN the System applies player count constraints, THE System SHALL ensure sum of x[player] >= 2 (minimum) and sum of x[player] <= 9 (maximum).

4. WHEN the System applies nationality constraints, THE System SHALL ensure sum of x[player] for overseas players <= 1 and sum of x[player] for Indian players >= (total_selected - 1).

5. WHEN the System applies role-based constraints, THE System SHALL ensure sum of x[player] for wicket-keepers >= 1 (critical gap), sum of x[player] for spinners >= 1 (critical gap), and sum of x[player] for death bowlers >= 1 (high priority, soft constraint).

### Requirement 11: Scenario-Based Squad Generation

**User Story:** As a team strategist, I want multiple optimized squad options for different auction strategies, so that I can adapt based on live auction dynamics.

#### Acceptance Criteria

1. WHEN the System generates the Aggressive scenario squad, THE System SHALL set budget constraint to 14-16 Crores, prioritize 2-3 premium players with high value index, accept higher risk for star power, and generate optimized squad.

2. WHEN the System generates the Balanced scenario squad, THE System SHALL set budget constraint to 12-14 Crores, mix 1-2 premium players with 5-6 value picks, maintain moderate risk profile, and generate optimized squad (RECOMMENDED default).

3. WHEN the System generates the Conservative scenario squad, THE System SHALL set budget constraint to 9-11 Crores, focus on all value picks avoiding bidding wars, minimize risk exposure, and generate optimized squad.

4. WHEN the System compares scenarios, THE System SHALL generate a comparison table showing total spend, number of players, average value index, overall risk score, role coverage, and strategic trade-offs for each scenario.

5. WHEN the System provides scenario recommendations, THE System SHALL specify decision criteria: use Aggressive when confident in core squad, use Balanced as standard approach, use Conservative when market is uncertain or prefer depth over stars.

### Requirement 12: Auction Playbook Generation

**User Story:** As an auction participant, I want a clear playbook with max bids, priorities, and fallback options, so that I can make quick decisions during the live auction.

#### Acceptance Criteria

1. WHEN the System generates the priority matrix, THE System SHALL categorize players into CRITICAL (fight to max bid), HIGH (fight to 80% of max bid), MEDIUM (drop if exceeds 60%), and VALUE (never exceed base + ₹0.3 Cr) tiers.

2. WHEN the System creates decision trees for critical roles, THE System SHALL define primary target with max bid, secondary target with max bid, tertiary target with max bid, and ABORT condition if all exceed budget.

3. WHEN the System defines bidding rules for CRITICAL roles, THE System SHALL specify: fight aggressively up to max bid, don't let go easily, use early aggressive bid to scare competitors.

4. WHEN the System defines bidding rules for VALUE picks, THE System SHALL specify: never exceed base price + ₹0.3 Cr, walk away if bidding war starts, focus on opportunistic acquisitions.

5. WHEN the System generates the auction playbook document, THE System SHALL include priority matrix table, decision tree for each critical role (keeper, spinner, death bowler), bidding rules per tier, budget management strategy with dynamic reallocation rules, and fallback options for every position.

### Requirement 13: Strategy Document and Visualization Generation

**User Story:** As a submission reviewer, I want a professional PDF document with clear explanations, data visualizations, and justifications, so that I can evaluate the strategy comprehensively.

#### Acceptance Criteria

1. WHEN the System generates the Executive Summary section, THE System SHALL include RR's current situation (16 players, ₹16.05 Cr purse), critical gaps identified (keeper, spinner, death bowler, middle-order), approach overview (data-driven, ML-based, risk-aware), and final squad recommendation with total cost.

2. WHEN the System generates the Data-Driven Analysis section, THE System SHALL include Jaipur pitch intelligence table with empirical multipliers, auction market trends chart showing inflation by role, player valuation methodology explanation with formulas, and risk assessment framework description.

3. WHEN the System generates the Player Rankings section, THE System SHALL include top 50 players table sorted by risk-adjusted value, component score breakdown table (auditable), role-specific rankings (keepers, spinners, death bowlers), and risk profile summaries.

4. WHEN the System generates the Auction Simulation section, THE System SHALL include Monte Carlo results table showing success probabilities, optimal bid level recommendations with probability curves, and expected winning prices for top targets.

5. WHEN the System generates visualizations, THE System SHALL create squad composition pie chart (roles, nationality), budget allocation bar chart, batting depth chart (order 1-11), bowling variety chart (pace vs spin), age distribution histogram, value-for-money comparison chart, risk profile radar chart, auction probability curves, Jaipur pitch advantage bar chart, and historical price trends line chart.

### Requirement 14: Final Squad Justification

**User Story:** As a decision maker, I want detailed justification for each selected player, so that I understand why they were chosen and how they contribute to winning IPL 2026.

#### Acceptance Criteria

1. WHEN the System justifies each selected player, THE System SHALL explain which RR gap the player fills (keeper, spinner, death bowler, middle-order, utility), what the player's value proposition is (performance metrics, value index, risk score), why this player over alternatives (comparative analysis), and what the recommended max bid is with rationale.

2. WHEN the System analyzes squad balance, THE System SHALL show batting depth from positions 1-11 with backup options, bowling variety breakdown (pace vs spin, powerplay vs death), fielding coverage, and role versatility.

3. WHEN the System presents budget allocation, THE System SHALL show spending per role, percentage of total purse used, buffer amount remaining, and justification for allocation strategy.

4. WHEN the System explains how the squad wins IPL 2026, THE System SHALL describe strategic advantages (Jaipur pitch fit, role coverage), tactical flexibility (multiple batting orders, bowling combinations), match-winning combinations (key partnerships, death overs strength), and how the squad addresses RR's historical weaknesses.

5. WHEN the System completes the strategy document, THE System SHALL generate a PDF with all sections (Executive Summary, Data Analysis, Player Rankings, Auction Simulation, Final Squad, Auction Playbook, Winning Strategy), all visualizations embedded, appendix with detailed methodology, and total page count of 15-20 pages.

### Requirement 15: Model Validation and Quality Assurance

**User Story:** As a quality assurance analyst, I want comprehensive validation of all models and calculations, so that I can ensure accuracy and reliability of the system.

#### Acceptance Criteria

1. WHEN the System validates the FMV prediction model, THE System SHALL perform 5-fold cross-validation, compute R² score and ensure >= 0.60 (accounting for auction noise), compute Mean Absolute Error (MAE) and ensure <= ₹2.0 Cr, compute Root Mean Squared Error (RMSE) and ensure <= ₹3.0 Cr, and generate residual plots to check for bias.

2. WHEN the System validates empirical tactical boosts, THE System SHALL ensure minimum sample size of 50 balls bowled at Jaipur per bowling type, compute 95% confidence intervals for multipliers, flag low-confidence boosts (<30 balls), and provide alternative estimates using Bayesian priors if data is sparse.

3. WHEN the System validates the optimization solution, THE System SHALL verify all constraints are satisfied (budget, player count, nationality, roles), check for numerical stability (no rounding errors), test sensitivity to input changes (±10% in FMV), and ensure global optimum is reached (not local optimum).

4. WHEN the System validates Monte Carlo simulations, THE System SHALL ensure 10,000 runs per player for statistical significance, verify convergence (results stable after 5,000 runs), validate probability distributions (success probability between 0-1), and check for edge cases (all players unavailable, budget exhausted).

5. WHEN the System generates the validation report, THE System SHALL include model performance metrics (R², MAE, RMSE), confidence intervals for all empirical calculations, constraint satisfaction verification, sensitivity analysis results, and quality assurance sign-off confirming system readiness.
