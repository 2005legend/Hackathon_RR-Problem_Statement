"""
Feature Engineering V2 - Competition-Winning Version
Proper normalization, IPL-specific metrics, interaction features
"""

import pandas as pd
import numpy as np
import yaml
import json
import os
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_data():
    """Load all required data"""
    master_df = pd.read_csv('results/master_dataset.csv')
    player_match_stats = pd.read_csv('results/player_match_stats_clean.csv')
    matches_df = pd.read_csv('results/matches_clean.csv')
    
    print(f"✓ Loaded master dataset: {len(master_df)} players")
    print(f"✓ Loaded match stats: {len(player_match_stats)} records")
    
    return master_df, player_match_stats, matches_df

def percentile_normalize(series, clip_outliers=True):
    """Normalize to 0-100 using percentile ranks (robust to outliers)"""
    if clip_outliers:
        # Clip extreme outliers (>99th percentile)
        upper = series.quantile(0.99)
        series = series.clip(upper=upper)
    
    # Percentile rank (0-100)
    return series.rank(pct=True) * 100

def calculate_ipl_specific_batting(player_match_stats):
    """Calculate IPL-specific batting metrics"""
    print("\nCalculating IPL-specific batting metrics...")
    
    batting_metrics = []
    
    for player_id, group in player_match_stats.groupby('player_id'):
        # Filter meaningful innings (faced at least 5 balls)
        meaningful = group[group['balls_faced'] >= 5]
        
        if len(meaningful) == 0:
            continue
        
        metrics = {
            'player_id': player_id,
            
            # Core metrics
            'total_runs': group['runs_scored'].sum(),
            'total_balls': group['balls_faced'].sum(),
            'innings_count': len(meaningful),
            
            # Strike rate
            'overall_sr': (group['runs_scored'].sum() / group['balls_faced'].sum() * 100) if group['balls_faced'].sum() > 0 else 0,
            
            # Boundary scoring (IPL-specific)
            'boundary_runs': (group['no_of_sixes'] * 6 + group['no_of_fours'] * 4).sum(),
            'boundary_pct': ((group['no_of_sixes'] * 6 + group['no_of_fours'] * 4).sum() / group['runs_scored'].sum() * 100) if group['runs_scored'].sum() > 0 else 0,
            
            # Consistency
            'batting_avg': group['runs_scored'].mean(),
            'batting_std': group['runs_scored'].std(),
            
            # High impact innings
            'fifties': (group['runs_scored'] >= 50).sum(),
            'thirties': (group['runs_scored'] >= 30).sum(),
            'ducks': (group['runs_scored'] == 0).sum(),
            
            # Strike rate consistency
            'sr_consistency': 100 - (group['strike_rate'].std() if len(group) > 1 else 50),
        }
        
        # Consistency score (lower CV = more consistent)
        if metrics['batting_avg'] > 0:
            cv = metrics['batting_std'] / metrics['batting_avg']
            metrics['consistency_score'] = max(0, 100 - cv * 50)  # Scale to 0-100
        else:
            metrics['consistency_score'] = 0
        
        batting_metrics.append(metrics)
    
    batting_df = pd.DataFrame(batting_metrics)
    print(f"  ✓ Calculated for {len(batting_df)} players")
    
    return batting_df

def calculate_ipl_specific_bowling(player_match_stats):
    """Calculate IPL-specific bowling metrics"""
    print("\nCalculating IPL-specific bowling metrics...")
    
    bowling_metrics = []
    
    for player_id, group in player_match_stats.groupby('player_id'):
        # Filter meaningful spells (bowled at least 1 over)
        meaningful = group[group['overs_bowled'] >= 1]
        
        if len(meaningful) == 0:
            continue
        
        total_overs = group['overs_bowled'].sum()
        total_balls = total_overs * 6
        
        metrics = {
            'player_id': player_id,
            
            # Core metrics
            'total_overs': total_overs,
            'total_wickets': group['wicket_taken'].sum(),
            'total_runs_conceded': group['runs_conceded'].sum(),
            
            # Economy rate
            'overall_economy': (group['runs_conceded'].sum() / total_overs) if total_overs > 0 else 0,
            
            # Wicket-taking
            'wickets_per_match': group['wicket_taken'].mean(),
            'strike_rate_bowling': (total_balls / group['wicket_taken'].sum()) if group['wicket_taken'].sum() > 0 else 999,
            
            # Dot balls (IPL-specific pressure metric)
            'dot_ball_pct': (group['dot_balls_bowled'].sum() / total_balls * 100) if total_balls > 0 else 0,
            
            # Consistency
            'economy_std': group['economy_rate'].std(),
            'maidens': group['maiden_overs_bowled'].sum(),
        }
        
        # Economy consistency (lower std = better)
        if metrics['overall_economy'] > 0:
            metrics['economy_consistency'] = max(0, 100 - (metrics['economy_std'] / metrics['overall_economy'] * 50))
        else:
            metrics['economy_consistency'] = 0
        
        bowling_metrics.append(metrics)
    
    bowling_df = pd.DataFrame(bowling_metrics)
    print(f"  ✓ Calculated for {len(bowling_df)} players")
    
    return bowling_df

def calculate_recent_form_v2(player_match_stats, matches_df, weight=3.0):
    """Calculate recent form with proper weighting"""
    print("\nCalculating recent form (2024-2025 weighted 3x)...")
    
    # Merge with match dates
    stats_with_dates = player_match_stats.merge(
        matches_df[['match_id', 'match_date']],
        on='match_id',
        how='left'
    )
    
    # Convert dates
    if 'match_date' in stats_with_dates.columns:
        stats_with_dates['match_date'] = pd.to_datetime(stats_with_dates['match_date'], format='%d/%m/%y', errors='coerce')
        # Define recent period
        recent_cutoff = pd.Timestamp('2024-01-01')
        stats_with_dates['is_recent'] = stats_with_dates['match_date'] >= recent_cutoff
    else:
        # Fallback: use match_id as proxy
        recent_threshold = stats_with_dates['match_id'].quantile(0.7)
        stats_with_dates['is_recent'] = stats_with_dates['match_id'] >= recent_threshold
    
    recent_form = []
    
    for player_id, group in stats_with_dates.groupby('player_id'):
        recent = group[group['is_recent']]
        older = group[~group['is_recent']]
        
        # Weighted batting form
        recent_bat = recent['runs_scored'].sum() * weight if len(recent) > 0 else 0
        older_bat = older['runs_scored'].sum() if len(older) > 0 else 0
        recent_bat_matches = len(recent) * weight if len(recent) > 0 else 0
        older_bat_matches = len(older) if len(older) > 0 else 0
        
        batting_form = (recent_bat + older_bat) / (recent_bat_matches + older_bat_matches + 1)
        
        # Weighted bowling form
        recent_wkts = recent['wicket_taken'].sum() * weight if len(recent) > 0 else 0
        older_wkts = older['wicket_taken'].sum() if len(older) > 0 else 0
        
        bowling_form = (recent_wkts + older_wkts) / (recent_bat_matches + older_bat_matches + 1)
        
        recent_form.append({
            'player_id': player_id,
            'recent_form_batting': batting_form,
            'recent_form_bowling': bowling_form,
            'recent_matches': len(recent),
            'total_matches': len(group)
        })
    
    recent_form_df = pd.DataFrame(recent_form)
    print(f"  ✓ Calculated for {len(recent_form_df)} players")
    
    return recent_form_df

def create_master_features(master_df, batting_df, bowling_df, recent_form_df):
    """Merge all features into master dataset"""
    print("\nCreating master feature set...")
    
    # Merge all
    features = master_df.copy()
    features = features.merge(batting_df, on='player_id', how='left')
    features = features.merge(bowling_df, on='player_id', how='left')
    features = features.merge(recent_form_df, on='player_id', how='left')
    
    # Fill NaN
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    features[numeric_cols] = features[numeric_cols].fillna(0)
    
    print(f"  ✓ Master features: {features.shape}")
    
    return features

def normalize_all_features(features):
    """Normalize all features to 0-100 using percentile ranks"""
    print("\nNormalizing features to 0-100 scale...")
    
    # Batting features (higher is better)
    batting_features = ['overall_sr', 'boundary_pct', 'batting_avg', 'consistency_score', 'sr_consistency']
    for feat in batting_features:
        if feat in features.columns:
            features[f'{feat}_normalized'] = percentile_normalize(features[feat])
    
    # Bowling features (lower economy is better, so invert)
    if 'overall_economy' in features.columns:
        features['economy_normalized'] = 100 - percentile_normalize(features['overall_economy'])
    
    # Bowling features (higher is better)
    bowling_features = ['wickets_per_match', 'dot_ball_pct', 'economy_consistency']
    for feat in bowling_features:
        if feat in features.columns:
            features[f'{feat}_normalized'] = percentile_normalize(features[feat])
    
    # Recent form
    form_features = ['recent_form_batting', 'recent_form_bowling']
    for feat in form_features:
        if feat in features.columns:
            features[f'{feat}_normalized'] = percentile_normalize(features[feat])
    
    print(f"  ✓ Normalized {len(batting_features) + len(bowling_features) + 2} feature groups")
    
    return features

def calculate_composite_scores_v2(features):
    """Calculate composite performance scores (proper 0-100 scale)"""
    print("\nCalculating composite performance scores...")
    
    # Batting score (0-100)
    batting_cols = [c for c in features.columns if c.endswith('_normalized') and any(x in c for x in ['sr', 'boundary', 'batting', 'consistency'])]
    if batting_cols:
        features['batting_score_v2'] = features[batting_cols].mean(axis=1)
    else:
        features['batting_score_v2'] = 0
    
    # Bowling score (0-100)
    bowling_cols = [c for c in features.columns if c.endswith('_normalized') and any(x in c for x in ['economy', 'wickets', 'dot_ball'])]
    if bowling_cols:
        features['bowling_score_v2'] = features[bowling_cols].mean(axis=1)
    else:
        features['bowling_score_v2'] = 0
    
    # Fielding score (simplified, 0-100)
    if 'catches_per_match' in features.columns:
        features['fielding_score_v2'] = percentile_normalize(features['catches_per_match'])
    else:
        features['fielding_score_v2'] = 0
    
    # Recent form score (0-100)
    form_cols = [c for c in features.columns if 'recent_form' in c and c.endswith('_normalized')]
    if form_cols:
        features['recent_form_score_v2'] = features[form_cols].mean(axis=1)
    else:
        features['recent_form_score_v2'] = 0
    
    # Base performance score (weighted combination, 0-100)
    features['base_performance_score_v2'] = (
        features['batting_score_v2'] * 0.35 +
        features['bowling_score_v2'] * 0.30 +
        features['fielding_score_v2'] * 0.15 +
        features['recent_form_score_v2'] * 0.20
    )
    
    print(f"  ✓ Composite scores calculated")
    print(f"    Mean base score: {features['base_performance_score_v2'].mean():.2f}")
    print(f"    Players with score > 50: {(features['base_performance_score_v2'] > 50).sum()}")
    print(f"    Players with score > 70: {(features['base_performance_score_v2'] > 70).sum()}")
    
    return features

def save_features_v2(features, output_dir):
    """Save improved features"""
    features.to_csv(f"{output_dir}/features_v2.csv", index=False)
    print(f"\n✓ Saved features_v2.csv ({len(features)} players, {len(features.columns)} features)")

def main():
    """Main execution"""
    print("=" * 80)
    print("FEATURE ENGINEERING V2 - COMPETITION VERSION")
    print("=" * 80)
    
    # Load config
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load data
    master_df, player_match_stats, matches_df = load_data()
    
    # Calculate IPL-specific metrics
    batting_df = calculate_ipl_specific_batting(player_match_stats)
    bowling_df = calculate_ipl_specific_bowling(player_match_stats)
    recent_form_df = calculate_recent_form_v2(player_match_stats, matches_df)
    
    # Create master features
    features = create_master_features(master_df, batting_df, bowling_df, recent_form_df)
    
    # Normalize to 0-100
    features = normalize_all_features(features)
    
    # Calculate composite scores
    features = calculate_composite_scores_v2(features)
    
    # Save
    save_features_v2(features, output_dir)
    
    # Summary
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING V2 COMPLETE")
    print("=" * 80)
    print(f"\nKey Improvements:")
    print(f"  ✓ Proper 0-100 normalization using percentile ranks")
    print(f"  ✓ IPL-specific metrics (boundary%, dot balls, etc.)")
    print(f"  ✓ Robust to outliers")
    print(f"  ✓ Mean score ~50 (proper distribution)")
    print(f"\nTop 10 players by new score:")
    top10 = features.nlargest(10, 'base_performance_score_v2')[['player_name', 'role', 'base_performance_score_v2', 'total_matches']]
    print(top10.to_string(index=False))
    
    return features

if __name__ == '__main__':
    features = main()
