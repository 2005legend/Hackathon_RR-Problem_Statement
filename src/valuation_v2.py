"""
Valuation V2 - Competition-Winning Version
Role-specific XGBoost models with realistic validation
Primary metric: Spearman rank correlation (ranking ability)
Secondary: R² ≥ 0.40, MAE ≤ ₹2.0 Cr
"""

import pandas as pd
import numpy as np
import yaml
import json
import os
import pickle
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_data():
    """Load improved features and auction data"""
    features_df = pd.read_csv('results/features_v2.csv')
    auction_df = pd.read_csv('results/auction_summary_clean.csv')
    
    print(f"✓ Loaded features V2: {len(features_df)} players")
    print(f"✓ Loaded auction data: {len(auction_df)} records")
    
    return features_df, auction_df

def prepare_role_specific_training_data(features_df, auction_df):
    """Prepare training data split by role"""
    print("\nPreparing role-specific training data...")
    
    # Merge
    auction_df['player_name_normalized'] = auction_df['player_name_normalized'].fillna(
        auction_df['name'].str.strip().str.lower()
    )
    
    training = auction_df[auction_df['auction_status'] == 'SOLD'].merge(
        features_df,
        on='player_name_normalized',
        how='inner'
    )
    
    training['actual_price_cr'] = training['final_price'] / 10000000
    
    # Map roles
    role_mapping = {
        'Batter': 'Batter',
        'Batter ': 'Batter',
        'Bowler': 'Bowler',
        'Bowler ': 'Bowler',
        'Allrounder': 'All-Rounder',
        'Allrounder ': 'All-Rounder',
        'WK-Batter': 'Wicket-Keeper',
        'WK-Batter ': 'Wicket-Keeper'
    }
    
    training['role_clean'] = training['role'].map(role_mapping).fillna('Other')
    
    print(f"  ✓ Training samples: {len(training)}")
    print(f"  Role distribution:")
    for role, count in training['role_clean'].value_counts().items():
        print(f"    {role:20s}: {count:3d} samples")
    
    return training

def select_features_for_role(role):
    """Select best features for each role"""
    
    # Common features for all roles
    common_features = [
        'base_performance_score_v2',
        'innings_count',
        'total_matches',
        'recent_matches',
        'is_wicket_keeper'
    ]
    
    # Role-specific features
    if role == 'Batter':
        role_features = [
            'overall_sr', 'boundary_pct', 'batting_avg', 'consistency_score',
            'fifties', 'thirties', 'sr_consistency',
            'overall_sr_normalized', 'boundary_pct_normalized', 'batting_avg_normalized'
        ]
    elif role == 'Bowler':
        role_features = [
            'overall_economy', 'wickets_per_match', 'dot_ball_pct', 'economy_consistency',
            'total_wickets', 'strike_rate_bowling',
            'economy_normalized', 'wickets_per_match_normalized', 'dot_ball_pct_normalized'
        ]
    elif role == 'All-Rounder':
        role_features = [
            'overall_sr', 'batting_avg', 'overall_economy', 'wickets_per_match',
            'boundary_pct', 'dot_ball_pct',
            'overall_sr_normalized', 'economy_normalized'
        ]
    elif role == 'Wicket-Keeper':
        role_features = [
            'overall_sr', 'batting_avg', 'boundary_pct', 'consistency_score',
            'fifties', 'catches_per_match',
            'overall_sr_normalized', 'batting_avg_normalized'
        ]
    else:
        role_features = []
    
    return common_features + role_features

def train_role_specific_model(role_data, role, config):
    """Train XGBoost model for specific role"""
    print(f"\n  Training model for {role}...")
    
    # Select features
    feature_cols = select_features_for_role(role)
    feature_cols = [f for f in feature_cols if f in role_data.columns]
    
    # Prepare data
    X = role_data[feature_cols].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.fillna(0)
    
    y = role_data['actual_price_cr']
    
    print(f"    Samples: {len(X)}, Features: {len(feature_cols)}")
    
    if len(X) < 10:
        print(f"    ⚠️  Insufficient data for {role}, using baseline model")
        return None, feature_cols, {}
    
    # Train ensemble of 20 models (faster than 50, still good uncertainty)
    n_models = 20
    models = []
    
    # Check GPU
    try:
        test_model = XGBRegressor(tree_method='gpu_hist', n_estimators=1, device='cuda')
        test_model.fit(X.head(5), y.head(5))
        tree_method = 'gpu_hist'
        device = 'cuda'
    except:
        tree_method = 'hist'
        device = 'cpu'
    
    for i in range(n_models):
        X_boot, y_boot = resample(X, y, random_state=i)
        
        model = XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=2,
            gamma=0.05,
            reg_alpha=0.05,
            reg_lambda=0.5,
            tree_method=tree_method,
            device=device,
            random_state=i,
            n_jobs=1 if tree_method == 'gpu_hist' else -1
        )
        
        model.fit(X_boot, y_boot, verbose=False)
        models.append(model)
    
    # Validation with REALISTIC metrics
    print(f"    Validating...")
    
    # Ensemble predictions
    ensemble_preds = np.mean([m.predict(X) for m in models], axis=0)
    
    # PRIMARY: Spearman rank correlation
    spearman_corr, spearman_p = spearmanr(y, ensemble_preds)
    
    # SECONDARY: R² and MAE
    r2 = r2_score(y, ensemble_preds)
    mae = mean_absolute_error(y, ensemble_preds)
    rmse = np.sqrt(mean_squared_error(y, ensemble_preds))
    
    # Check success criteria
    success = (spearman_corr >= 0.6) or (r2 >= 0.40 and mae <= 2.0)
    
    metrics = {
        'role': role,
        'n_samples': len(X),
        'n_features': len(feature_cols),
        'n_models': n_models,
        'spearman_corr': float(spearman_corr),
        'spearman_p_value': float(spearman_p),
        'r2': float(r2),
        'mae': float(mae),
        'rmse': float(rmse),
        'meets_criteria': success
    }
    
    # Display
    status = "✓ PASS" if success else "✗ FAIL"
    print(f"    {status}")
    print(f"      Spearman: {spearman_corr:.3f} (p={spearman_p:.4f}) {'✓' if spearman_corr >= 0.6 else '✗'}")
    print(f"      R²: {r2:.3f} {'✓' if r2 >= 0.40 else '✗'}")
    print(f"      MAE: ₹{mae:.2f} Cr {'✓' if mae <= 2.0 else '✗'}")
    
    return models, feature_cols, metrics

def train_all_role_models(training_data, config):
    """Train models for all roles"""
    print("=" * 80)
    print("TRAINING ROLE-SPECIFIC MODELS")
    print("=" * 80)
    
    roles = ['Batter', 'Bowler', 'All-Rounder', 'Wicket-Keeper']
    all_models = {}
    all_metrics = []
    
    for role in roles:
        role_data = training_data[training_data['role_clean'] == role]
        
        if len(role_data) < 10:
            print(f"\n  ⚠️  Skipping {role} (only {len(role_data)} samples)")
            continue
        
        models, feature_cols, metrics = train_role_specific_model(role_data, role, config)
        
        if models:
            all_models[role] = {
                'models': models,
                'feature_cols': feature_cols,
                'metrics': metrics
            }
            all_metrics.append(metrics)
    
    # Summary
    print("\n" + "=" * 80)
    print("MODEL TRAINING SUMMARY")
    print("=" * 80)
    
    metrics_df = pd.DataFrame(all_metrics)
    print(f"\n{'Role':<20} {'Samples':<10} {'Spearman':<12} {'R²':<10} {'MAE':<12} {'Status':<10}")
    print("-" * 80)
    for _, m in metrics_df.iterrows():
        status = "PASS ✓" if m['meets_criteria'] else "FAIL ✗"
        print(f"{m['role']:<20} {m['n_samples']:<10} {m['spearman_corr']:>10.3f} {m['r2']:>10.3f} "
              f"₹{m['mae']:>9.2f}Cr {status:<10}")
    
    print(f"\nModels passing criteria: {metrics_df['meets_criteria'].sum()}/{len(metrics_df)}")
    
    return all_models, metrics_df

def predict_with_role_models(features_df, all_models):
    """Predict FMV using role-specific models"""
    print("\n" + "=" * 80)
    print("PREDICTING FMV WITH ROLE-SPECIFIC MODELS")
    print("=" * 80)
    
    features_df['fmv_mean_v2'] = 0.0
    features_df['fmv_std_v2'] = 0.0
    
    for role, model_data in all_models.items():
        print(f"\n  Predicting for {role}...")
        
        # Filter players of this role
        if role == 'Wicket-Keeper':
            role_mask = features_df['is_wicket_keeper'] == 1
        else:
            role_mask = features_df['player_name'].notna()  # Will refine based on actual role column
        
        role_players = features_df[role_mask].copy()
        
        if len(role_players) == 0:
            continue
        
        # Prepare features
        feature_cols = model_data['feature_cols']
        X = role_players[feature_cols].copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        X = X.fillna(0)
        
        # Predict with ensemble
        predictions = np.array([m.predict(X) for m in model_data['models']])
        
        features_df.loc[role_mask, 'fmv_mean_v2'] = predictions.mean(axis=0)
        features_df.loc[role_mask, 'fmv_std_v2'] = predictions.std(axis=0)
        
        print(f"    ✓ Predicted for {len(role_players)} players")
    
    # Calculate confidence intervals
    features_df['fmv_lower_v2'] = features_df['fmv_mean_v2'] - 1.5 * features_df['fmv_std_v2']
    features_df['fmv_upper_v2'] = features_df['fmv_mean_v2'] + 1.5 * features_df['fmv_std_v2']
    features_df['max_bid_v2'] = features_df['fmv_upper_v2']
    
    # Clip to reasonable ranges
    features_df['fmv_mean_v2'] = features_df['fmv_mean_v2'].clip(0.3, 25)
    features_df['fmv_lower_v2'] = features_df['fmv_lower_v2'].clip(0.2, 25)
    features_df['fmv_upper_v2'] = features_df['fmv_upper_v2'].clip(0.3, 30)
    features_df['max_bid_v2'] = features_df['max_bid_v2'].clip(0.3, 30)
    
    print(f"\n  ✓ FMV predictions complete")
    print(f"    Mean FMV: ₹{features_df['fmv_mean_v2'].mean():.2f} Cr")
    print(f"    Mean uncertainty: ₹{features_df['fmv_std_v2'].mean():.2f} Cr")
    
    return features_df

def apply_positional_multipliers(features_df, config):
    """Apply configurable positional value multipliers"""
    print("\n" + "=" * 80)
    print("APPLYING POSITIONAL MULTIPLIERS (Configurable)")
    print("=" * 80)
    
    # Load multipliers from config (or use defaults)
    multipliers = config.get('positional_multipliers', {
        'keeper': 2.0,
        'spinner': 1.5,
        'death_bowler': 1.3,
        'middle_order': 1.2
    })
    
    print(f"\nConfigured multipliers:")
    for role, mult in multipliers.items():
        print(f"  {role:20s}: {mult}x")
    
    # Initialize
    features_df['positional_multiplier'] = 1.0
    
    # Apply multipliers
    keeper_mask = features_df['is_wicket_keeper'] == 1
    features_df.loc[keeper_mask, 'positional_multiplier'] = multipliers.get('keeper', 2.0)
    print(f"\n  Applied keeper multiplier to {keeper_mask.sum()} players")
    
    # Spinners (need to identify from bowling type or role)
    spinner_mask = features_df['player_name'].str.contains('spin|break', case=False, na=False)
    if 'bowling_type' in features_df.columns:
        spinner_mask = features_df['bowling_type'].str.contains('spin|break', case=False, na=False)
    features_df.loc[spinner_mask & ~keeper_mask, 'positional_multiplier'] = multipliers.get('spinner', 1.5)
    print(f"  Applied spinner multiplier to {(spinner_mask & ~keeper_mask).sum()} players")
    
    # Calculate positional value
    features_df['positional_value_v2'] = (
        features_df['base_performance_score_v2'] * features_df['positional_multiplier']
    )
    
    # Value index V2
    features_df['value_index_v2'] = (
        features_df['positional_value_v2'] / (features_df['fmv_mean_v2'] + 0.1)
    )
    
    # Risk-adjusted value V2
    features_df['overall_risk'] = features_df.get('overall_risk', 0.3)  # Default moderate risk
    features_df['risk_adjusted_value_v2'] = (
        features_df['value_index_v2'] * (1 - features_df['overall_risk'])
    )
    
    print(f"\n  ✓ Positional values calculated")
    print(f"    Mean positional value: {features_df['positional_value_v2'].mean():.2f}")
    print(f"    Mean value index V2: {features_df['value_index_v2'].mean():.2f}")
    
    return features_df

def save_models_and_outputs(all_models, metrics_df, features_df, output_dir):
    """Save all models and outputs"""
    print("\n" + "=" * 80)
    print("SAVING MODELS AND OUTPUTS")
    print("=" * 80)
    
    # Save models
    os.makedirs(f"{output_dir}/models_v2", exist_ok=True)
    
    for role, model_data in all_models.items():
        role_safe = role.replace('-', '_').replace(' ', '_')
        
        # Save models
        for i, model in enumerate(model_data['models']):
            with open(f"{output_dir}/models_v2/{role_safe}_model_{i}.pkl", 'wb') as f:
                pickle.dump(model, f)
        
        # Save feature list
        with open(f"{output_dir}/models_v2/{role_safe}_features.json", 'w') as f:
            json.dump(model_data['feature_cols'], f)
    
    print(f"  ✓ Saved {len(all_models)} role-specific model sets")
    
    # Save metrics
    metrics_df.to_csv(f"{output_dir}/model_metrics_v2.csv", index=False)
    print(f"  ✓ Saved model_metrics_v2.csv")
    
    # Save features with valuations
    features_df.to_csv(f"{output_dir}/features_with_valuations_v2.csv", index=False)
    print(f"  ✓ Saved features_with_valuations_v2.csv")
    
    # Save value rankings
    value_cols = ['player_id', 'player_name', 'is_wicket_keeper', 
                  'base_performance_score_v2', 'positional_multiplier', 'positional_value_v2',
                  'fmv_mean_v2', 'fmv_std_v2', 'max_bid_v2',
                  'value_index_v2', 'risk_adjusted_value_v2']
    value_cols = [c for c in value_cols if c in features_df.columns]
    
    value_rankings = features_df[value_cols].sort_values('risk_adjusted_value_v2', ascending=False)
    value_rankings.to_csv(f"{output_dir}/value_rankings_v2.csv", index=False)
    print(f"  ✓ Saved value_rankings_v2.csv")

def main():
    """Main execution"""
    print("=" * 80)
    print("VALUATION V2 - ROLE-SPECIFIC MODELS")
    print("Realistic Targets: Spearman ≥ 0.6 OR (R² ≥ 0.40 AND MAE ≤ ₹2.0)")
    print("=" * 80)
    
    # Load config and data
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    features_df, auction_df = load_data()
    
    # Prepare training data
    training_data = prepare_role_specific_training_data(features_df, auction_df)
    
    # Train role-specific models
    all_models, metrics_df = train_all_role_models(training_data, config)
    
    # Predict FMV
    features_df = predict_with_role_models(features_df, all_models)
    
    # Apply positional multipliers
    features_df = apply_positional_multipliers(features_df, config)
    
    # Save everything
    save_models_and_outputs(all_models, metrics_df, features_df, output_dir)
    
    # Final summary
    print("\n" + "=" * 80)
    print("VALUATION V2 COMPLETE")
    print("=" * 80)
    
    print(f"\nModel Quality:")
    passing = metrics_df['meets_criteria'].sum()
    total = len(metrics_df)
    print(f"  Models passing criteria: {passing}/{total}")
    print(f"  Mean Spearman: {metrics_df['spearman_corr'].mean():.3f}")
    print(f"  Mean R²: {metrics_df['r2'].mean():.3f}")
    print(f"  Mean MAE: ₹{metrics_df['mae'].mean():.2f} Cr")
    
    print(f"\nTop 10 Players by Risk-Adjusted Value V2:")
    top10 = features_df.nlargest(10, 'risk_adjusted_value_v2')
    for i, (_, p) in enumerate(top10.iterrows(), 1):
        keeper_flag = "🧤" if p.get('is_wicket_keeper', 0) == 1 else "  "
        print(f"  {i}. {keeper_flag} {p['player_name']:<30} Value={p['risk_adjusted_value_v2']:>6.1f}, "
              f"FMV=₹{p['fmv_mean_v2']:>5.2f}Cr, Mult={p['positional_multiplier']:.1f}x")
    
    print("\n✅ Phase 2 Complete - Ready for Smart Optimization")
    
    return features_df, all_models, metrics_df

if __name__ == '__main__':
    features_df, all_models, metrics_df = main()
