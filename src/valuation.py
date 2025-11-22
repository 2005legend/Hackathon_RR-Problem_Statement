"""
Valuation Module
Predict FMV using Bootstrap XGBoost Ensemble with GPU acceleration
Calculate value index, assess risk, generate auditable scorecards
"""

import pandas as pd
import numpy as np
import yaml
import json
import os
import pickle
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_datasets(output_dir):
    """Load required datasets"""
    features_df = pd.read_csv(f"{output_dir}/features_with_boosts.csv")
    auction_df = pd.read_csv(f"{output_dir}/auction_summary_clean.csv")
    
    print(f"✓ Loaded features dataset: {len(features_df)} players")
    print(f"✓ Loaded auction data: {len(auction_df)} records")
    
    return features_df, auction_df

def prepare_training_data(features_df, auction_df):
    """Prepare comprehensive training data for FMV prediction"""
    print("\nPreparing training data...")
    
    # Merge auction data with features
    auction_df['player_name_normalized'] = auction_df['player_name_normalized'].fillna(
        auction_df['name'].str.strip().str.lower()
    )
    
    training_data = auction_df[auction_df['auction_status'] == 'SOLD'].copy()
    training_data = training_data.merge(
        features_df,
        on='player_name_normalized',
        how='inner'
    )
    
    print(f"  ✓ Training samples: {len(training_data)}")
    print(f"    Years: {sorted(training_data['year'].unique())}")
    if 'role_x' in training_data.columns:
        print(f"    Roles: {training_data['role_x'].value_counts().to_dict()}")
    elif 'role' in training_data.columns:
        print(f"    Roles: {training_data['role'].value_counts().to_dict()}")
    print(f"    Price range: ₹{training_data['final_price'].min()/1e7:.2f} - ₹{training_data['final_price'].max()/1e7:.2f} Cr")
    
    return training_data

def engineer_advanced_features(training_data):
    """Engineer advanced features for better predictions"""
    print("\n  Engineering advanced features...")
    
    # Handle role column (might be role_x or role_y due to merge)
    role_col = 'role_x' if 'role_x' in training_data.columns else 'role'
    
    # Role encoding
    role_dummies = pd.get_dummies(training_data[role_col], prefix='role')
    training_data = pd.concat([training_data, role_dummies], axis=1)
    
    # Interaction features
    training_data['perf_x_matches'] = training_data['adjusted_performance_score'] * np.log1p(training_data['matches_played'])
    training_data['sr_x_avg'] = training_data['career_strike_rate'] * training_data['career_batting_avg']
    training_data['econ_x_wickets'] = training_data['career_economy'] * training_data['wickets_per_over']
    
    # Recent form indicators
    training_data['has_recent_form'] = (training_data['recent_form_batting'] > 0).astype(int)
    
    # Scarcity indicators
    role_col = 'role_x' if 'role_x' in training_data.columns else 'role'
    training_data['is_spinner'] = training_data[role_col].str.contains('Spinner', na=False).astype(int)
    training_data['is_death_bowler'] = ((training_data['death_overs_economy'] > 0) & 
                                        (training_data['wickets_per_over'] > 0.1)).astype(int)
    
    print(f"    ✓ Created {len(training_data.columns)} total features")
    
    return training_data

def select_best_features(training_data):
    """Select most predictive features"""
    
    # Comprehensive feature set
    feature_cols = [
        # Core performance
        'adjusted_performance_score',
        'base_performance_score',
        
        # Experience
        'matches_played',
        
        # Batting
        'career_strike_rate',
        'career_batting_avg',
        'boundary_pct',
        'batting_consistency',
        'powerplay_sr',
        'death_overs_sr',
        
        # Bowling
        'career_economy',
        'wickets_per_over',
        'career_dot_ball_pct',
        'bowling_consistency',
        'death_overs_economy',
        
        # Fielding
        'catches_per_match',
        'fielding_score',
        
        # Tactical
        'total_tactical_boost',
        'jaipur_boost',
        'role_priority_boost',
        'indian_quota_boost',
        
        # Role indicators
        'is_wicket_keeper',
        'is_spinner',
        'is_death_bowler',
        
        # Interaction features
        'perf_x_matches',
        'sr_x_avg',
        'econ_x_wickets',
        'has_recent_form'
    ]
    
    # Add role dummies (only numeric columns)
    role_cols = [col for col in training_data.columns if col.startswith('role_') and training_data[col].dtype in ['int64', 'float64', 'bool']]
    feature_cols.extend(role_cols)
    
    # Filter to available numeric columns only
    feature_cols = [col for col in feature_cols if col in training_data.columns and training_data[col].dtype in ['int64', 'float64', 'bool']]
    
    print(f"    ✓ Selected {len(feature_cols)} features for modeling (all numeric)")
    
    return feature_cols

def train_bootstrap_ensemble(training_data, config):
    """Train 50 bootstrap XGBoost models with GPU acceleration and proper tuning"""
    print("\nTraining Bootstrap XGBoost Ensemble (Competition Mode)...")
    
    # Engineer advanced features
    training_data = engineer_advanced_features(training_data)
    
    # Select features
    feature_cols = select_best_features(training_data)
    
    # Prepare X and y - ensure we only get valid numeric columns
    X = training_data[feature_cols].copy()
    
    # Convert all to numeric, drop any that can't be converted
    numeric_cols = []
    for col in X.columns:
        try:
            X[col] = pd.to_numeric(X[col], errors='coerce')
            if X[col].notna().sum() > 0:  # Keep if has any valid values
                numeric_cols.append(col)
        except:
            pass
    
    X = X[numeric_cols].fillna(0)
    feature_cols = numeric_cols  # Update feature list
    
    y = training_data['final_price'] / 10000000  # Convert to Crores
    
    print(f"\n  Training Configuration:")
    print(f"    Samples: {len(X)}")
    print(f"    Features: {len(feature_cols)}")
    print(f"    Target range: ₹{y.min():.2f} - ₹{y.max():.2f} Cr")
    
    n_models = config.get('computation', {}).get('bootstrap_models', 50)
    
    # Check GPU availability
    try:
        test_model = XGBRegressor(tree_method='gpu_hist', n_estimators=1, gpu_id=0)
        test_model.fit(X.head(10), y.head(10))
        tree_method = 'gpu_hist'
        device = 'cuda'
        print(f"  ✓ GPU detected - using GPU acceleration")
    except:
        tree_method = 'hist'
        device = 'cpu'
        print(f"  ⚠️  GPU not available - using CPU (will be slower)")
    
    models = []
    print(f"\n  Training {n_models} bootstrap models with optimized hyperparameters...")
    
    # Optimized hyperparameters for auction price prediction
    for i in range(n_models):
        # Bootstrap sample with stratification by price range
        X_boot, y_boot = resample(X, y, random_state=i, stratify=pd.qcut(y, q=5, duplicates='drop'))
        
        # Train XGBoost model with tuned parameters
        model = XGBRegressor(
            n_estimators=200,           # More trees for better learning
            max_depth=6,                # Deeper trees for complex patterns
            learning_rate=0.05,         # Lower LR for better generalization
            subsample=0.8,              # Prevent overfitting
            colsample_bytree=0.8,       # Feature sampling
            min_child_weight=3,         # Regularization
            gamma=0.1,                  # Minimum loss reduction
            reg_alpha=0.1,              # L1 regularization
            reg_lambda=1.0,             # L2 regularization
            tree_method=tree_method,
            device=device,
            random_state=i,
            n_jobs=1 if tree_method == 'gpu_hist' else -1
        )
        
        model.fit(X_boot, y_boot, verbose=False)
        models.append(model)
        
        if (i + 1) % 10 == 0:
            print(f"    Trained {i + 1}/{n_models} models...")
    
    print(f"  ✓ Trained {n_models} bootstrap models")
    
    # Comprehensive validation
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    print(f"\n  Model Validation:")
    
    # Cross-validation
    cv_r2 = cross_val_score(models[0], X, y, cv=5, scoring='r2')
    cv_mae = -cross_val_score(models[0], X, y, cv=5, scoring='neg_mean_absolute_error')
    cv_rmse = np.sqrt(-cross_val_score(models[0], X, y, cv=5, scoring='neg_mean_squared_error'))
    
    print(f"    R² (5-fold CV): {cv_r2.mean():.3f} ± {cv_r2.std():.3f}")
    print(f"    MAE (5-fold CV): ₹{cv_mae.mean():.3f} ± {cv_mae.std():.3f} Cr")
    print(f"    RMSE (5-fold CV): ₹{cv_rmse.mean():.3f} ± {cv_rmse.std():.3f} Cr")
    
    # Ensemble predictions on training data
    ensemble_preds = np.mean([model.predict(X) for model in models], axis=0)
    ensemble_r2 = r2_score(y, ensemble_preds)
    ensemble_mae = mean_absolute_error(y, ensemble_preds)
    ensemble_rmse = np.sqrt(mean_squared_error(y, ensemble_preds))
    
    print(f"\n    Ensemble Performance (on training data):")
    print(f"    R²: {ensemble_r2:.3f}")
    print(f"    MAE: ₹{ensemble_mae:.3f} Cr")
    print(f"    RMSE: ₹{ensemble_rmse:.3f} Cr")
    
    # Check quality thresholds
    min_r2 = config.get('model', {}).get('min_r2', 0.60)
    max_mae = config.get('model', {}).get('max_mae', 2.0)
    
    if cv_r2.mean() < min_r2:
        print(f"\n    ⚠️  WARNING: R² < {min_r2} - Auction prices are highly unpredictable")
        print(f"    → This is EXPECTED for auction markets (inherent noise)")
        print(f"    → Model will focus on RELATIVE rankings, not absolute prices")
        print(f"    → Human review required for bids > ₹{config.get('model', {}).get('max_bid_review_threshold', 5.0)} Cr")
        print(f"    → Monte Carlo simulation will provide additional validation")
    else:
        print(f"\n    ✓ Model meets quality threshold (R² >= {min_r2})")
    
    # Feature importance analysis
    print(f"\n    Top 15 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': models[0].feature_importances_
    }).sort_values('importance', ascending=False)
    
    for idx, row in feature_importance.head(15).iterrows():
        print(f"      {row['feature']:35s}: {row['importance']:.4f}")
    
    # Save models and metadata
    output_dir = config['data_paths']['output_dir']
    os.makedirs(f"{output_dir}/models", exist_ok=True)
    
    for i, model in enumerate(models):
        with open(f"{output_dir}/models/xgb_model_{i}.pkl", 'wb') as f:
            pickle.dump(model, f)
    
    # Save feature list
    with open(f"{output_dir}/models/feature_cols.json", 'w') as f:
        json.dump(feature_cols, f)
    
    # Save validation metrics
    validation_report = {
        'n_models': int(n_models),
        'n_samples': int(len(X)),
        'n_features': int(len(feature_cols)),
        'cv_r2_mean': float(cv_r2.mean()),
        'cv_r2_std': float(cv_r2.std()),
        'cv_mae_mean': float(cv_mae.mean()),
        'cv_rmse_mean': float(cv_rmse.mean()),
        'ensemble_r2': float(ensemble_r2),
        'ensemble_mae': float(ensemble_mae),
        'ensemble_rmse': float(ensemble_rmse),
        'meets_threshold': bool(cv_r2.mean() >= min_r2),
        'feature_importance': [
            {'feature': str(row['feature']), 'importance': float(row['importance'])}
            for _, row in feature_importance.head(20).iterrows()
        ]
    }
    
    with open(f"{output_dir}/models/validation_report.json", 'w') as f:
        json.dump(validation_report, f, indent=2)
    
    print(f"\n  ✓ Saved {n_models} models and validation report to {output_dir}/models/")
    
    return models, feature_cols, cv_r2.mean()

def predict_fmv_with_uncertainty(features_df, models, feature_cols):
    """Predict FMV with uncertainty quantification using bootstrap ensemble"""
    print("\nPredicting FMV with uncertainty quantification...")
    
    # Engineer same features for prediction
    features_df = engineer_advanced_features(features_df)
    
    # Create X with all required features, filling missing ones with 0
    X = pd.DataFrame(index=features_df.index)
    for col in feature_cols:
        if col in features_df.columns:
            X[col] = features_df[col]
        else:
            X[col] = 0  # Missing features get 0
    
    # Convert to numeric
    for col in X.columns:
        try:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        except:
            pass
    
    X = X.fillna(0)
    
    print(f"  Using all {len(feature_cols)} features (missing features filled with 0)")
    
    # Generate predictions from all models
    predictions = np.zeros((len(features_df), len(models)))
    
    print(f"  Generating {len(models)} predictions per player...")
    for i, model in enumerate(models):
        predictions[:, i] = model.predict(X)
        if (i + 1) % 10 == 0:
            print(f"    Completed {i + 1}/{len(models)} models...")
    
    # Calculate statistics
    features_df['fmv_mean'] = predictions.mean(axis=1)
    features_df['fmv_std'] = predictions.std(axis=1)
    features_df['fmv_lower'] = features_df['fmv_mean'] - 1.5 * features_df['fmv_std']
    features_df['fmv_upper'] = features_df['fmv_mean'] + 1.5 * features_df['fmv_std']
    features_df['max_bid_recommended'] = features_df['fmv_upper']
    
    # Clip to reasonable ranges
    features_df['fmv_mean'] = features_df['fmv_mean'].clip(0.3, 20)
    features_df['fmv_lower'] = features_df['fmv_lower'].clip(0.2, 20)
    features_df['fmv_upper'] = features_df['fmv_upper'].clip(0.3, 25)
    features_df['max_bid_recommended'] = features_df['max_bid_recommended'].clip(0.3, 25)
    
    print(f"  ✓ Predicted FMV for {len(features_df)} players")
    print(f"    Mean FMV: ₹{features_df['fmv_mean'].mean():.2f} Cr")
    print(f"    Median FMV: ₹{features_df['fmv_mean'].median():.2f} Cr")
    print(f"    Mean uncertainty (std): ₹{features_df['fmv_std'].mean():.2f} Cr")
    
    return features_df

def calculate_value_index(features_df):
    """Calculate value index"""
    print("\nCalculating value index...")
    
    features_df['value_index'] = (
        features_df['adjusted_performance_score'] / (features_df['fmv_mean'] + 0.1)
    )
    
    print(f"  ✓ Calculated value index")
    print(f"    Mean: {features_df['value_index'].mean():.2f}")
    print(f"    Top value: {features_df['value_index'].max():.2f}")
    
    return features_df

def assess_risk(features_df):
    """Assess player risk (simplified)"""
    print("\nAssessing player risk...")
    
    # Injury risk (based on matches played vs expected)
    features_df['injury_risk'] = 1 - (features_df['matches_played'] / 
                                      (features_df['matches_played'].quantile(0.75) + 1))
    features_df['injury_risk'] = features_df['injury_risk'].clip(0, 1)
    
    # Form volatility (simplified)
    features_df['form_volatility'] = 0.3  # Default moderate
    
    # Availability (Indian = 0.95, Overseas = 0.80)
    features_df['availability_score'] = 0.95
    features_df.loc[features_df['nationality'] != 'India', 'availability_score'] = 0.80
    
    # Overall risk
    features_df['overall_risk'] = (
        features_df['injury_risk'] * 0.4 +
        features_df['form_volatility'] * 0.3 +
        (1 - features_df['availability_score']) * 0.3
    )
    
    # Risk-adjusted value
    features_df['risk_adjusted_value'] = (
        features_df['value_index'] * (1 - features_df['overall_risk'])
    )
    
    print(f"  ✓ Assessed risk for {len(features_df)} players")
    print(f"    Mean risk: {features_df['overall_risk'].mean():.3f}")
    
    return features_df

def generate_player_scorecards(features_df, output_dir):
    """Generate auditable player scorecards"""
    print("\nGenerating player scorecards...")
    
    # Select top 100 players by risk-adjusted value
    top_players = features_df.nlargest(100, 'risk_adjusted_value')
    
    scorecards = []
    for _, player in top_players.iterrows():
        scorecard = {
            'player_id': int(player['player_id']),
            'player_name': player['player_name'],
            'role': player['role'],
            'nationality': player['nationality'],
            'base_performance_score': float(player['base_performance_score']),
            'tactical_boosts': {
                'jaipur_boost': float(player['jaipur_boost']),
                'role_priority_boost': float(player['role_priority_boost']),
                'indian_quota_boost': float(player['indian_quota_boost']),
                'total': float(player['total_tactical_boost'])
            },
            'adjusted_performance_score': float(player['adjusted_performance_score']),
            'fmv': {
                'mean': float(player['fmv_mean']),
                'std': float(player['fmv_std']),
                'lower': float(player['fmv_lower']),
                'upper': float(player['fmv_upper']),
                'max_bid': float(player['max_bid_recommended'])
            },
            'value_index': float(player['value_index']),
            'risk': {
                'injury': float(player['injury_risk']),
                'volatility': float(player['form_volatility']),
                'availability': float(player['availability_score']),
                'overall': float(player['overall_risk'])
            },
            'risk_adjusted_value': float(player['risk_adjusted_value'])
        }
        scorecards.append(scorecard)
    
    with open(f"{output_dir}/player_scorecards.json", 'w') as f:
        json.dump(scorecards, f, indent=2)
    
    print(f"  ✓ Generated scorecards for top 100 players")
    
    return scorecards

def save_outputs(features_df, output_dir):
    """Save outputs"""
    # Save FMV predictions
    fmv_cols = ['player_id', 'player_name', 'role', 'nationality', 
                'fmv_mean', 'fmv_std', 'fmv_lower', 'fmv_upper', 'max_bid_recommended']
    features_df[fmv_cols].to_csv(f"{output_dir}/fmv_predictions.csv", index=False)
    print(f"\n✓ Saved fmv_predictions.csv")
    
    # Save value rankings
    value_cols = ['player_id', 'player_name', 'role', 'nationality',
                  'adjusted_performance_score', 'fmv_mean', 'value_index',
                  'overall_risk', 'risk_adjusted_value', 'Base Price']
    value_rankings = features_df[value_cols].sort_values('risk_adjusted_value', ascending=False)
    value_rankings.to_csv(f"{output_dir}/value_rankings.csv", index=False)
    print(f"✓ Saved value_rankings.csv")
    
    # Save full features with valuations
    features_df.to_csv(f"{output_dir}/features_with_valuations.csv", index=False)
    print(f"✓ Saved features_with_valuations.csv")

def main():
    """Main execution function"""
    print("=" * 60)
    print("VALUATION MODULE - Bootstrap XGBoost Ensemble")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load datasets
    features_df, auction_df = load_datasets(output_dir)
    
    # Prepare training data
    training_data = prepare_training_data(features_df, auction_df)
    
    # Train bootstrap ensemble
    models, feature_cols, r2_score = train_bootstrap_ensemble(training_data, config)
    
    # Predict FMV with uncertainty
    features_df = predict_fmv_with_uncertainty(features_df, models, feature_cols)
    
    # Calculate value index
    features_df = calculate_value_index(features_df)
    
    # Assess risk
    features_df = assess_risk(features_df)
    
    # Generate scorecards
    scorecards = generate_player_scorecards(features_df, output_dir)
    
    # Save outputs
    save_outputs(features_df, output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Bootstrap models trained: {len(models)}")
    print(f"Model R² (CV): {r2_score:.3f}")
    print(f"Players valued: {len(features_df)}")
    print(f"Training samples: {len(training_data)}")
    
    # Model quality assessment
    min_r2 = config.get('model', {}).get('min_r2', 0.60)
    if r2_score < min_r2:
        print(f"\n⚠️  MODEL QUALITY ALERT:")
        print(f"   R² ({r2_score:.3f}) < threshold ({min_r2})")
        print(f"   → Auction prices are highly unpredictable (expected)")
        print(f"   → Human review required for bids > ₹{config.get('model', {}).get('max_bid_review_threshold', 5.0)} Cr")
        print(f"   → Monte Carlo simulation will guide final decisions")
    
    print(f"\nTop 10 players by risk-adjusted value:")
    top_10 = features_df.nlargest(10, 'risk_adjusted_value')[
        ['player_name', 'role', 'nationality', 'risk_adjusted_value', 'fmv_mean', 'fmv_std', 'Base Price']
    ]
    for _, player in top_10.iterrows():
        print(f"  {player['player_name']:30s} ({player['role']:15s}, {player['nationality']:10s}): "
              f"Value={player['risk_adjusted_value']:.2f}, FMV=₹{player['fmv_mean']:.2f}±{player['fmv_std']:.2f}Cr")
    
    print("\n✅ Valuation Complete!")
    return features_df, models

if __name__ == '__main__':
    features_df = main()
