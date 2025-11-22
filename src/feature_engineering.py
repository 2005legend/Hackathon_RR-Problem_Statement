"""
Feature Engineering Module
Transform raw data into meaningful features for analysis and modeling
"""

import pandas as pd
import numpy as np
import yaml
import json
import os
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_master_dataset(output_dir):
    """Load master dataset from data integration"""
    master_df = pd.read_csv(f"{output_dir}/master_dataset.csv")
    player_match_stats_df = pd.read_csv(f"{output_dir}/player_match_stats_clean.csv")
    matches_df = pd.read_csv(f"{output_dir}/matches_clean.csv")
    
    print(f"✓ Loaded master dataset: {len(master_df)} players")
    print(f"✓ Loaded match stats: {len(player_match_stats_df)} records")
    print(f"✓ Loaded matches: {len(matches_df)} matches")
    
    return master_df, player_match_stats_df, matches_df

def calculate_phase_strike_rates(player_match_stats_df):
    """Calculate strike rates by phase (PP, middle, death)"""
    print("Calculating phase-wise strike rates...")
    
    # For now, use overall strike rate as proxy
    # In production, would need ball-by-ball data for phase analysis
    phase_sr = player_match_stats_df.groupby('player_id').agg({
        'strike_rate': 'mean'
    }).rename(columns={'strike_rate': 'avg_strike_rate'})
    
    # Estimate phase SRs (simplified - would need ball-by-ball data for accuracy)
    phase_sr['powerplay_sr'] = phase_sr['avg_strike_rate'] * 1.1  # PP typically higher
    phase_sr['middle_overs_sr'] = phase_sr['avg_strike_rate'] * 0.95  # Middle slower
    phase_sr['death_overs_sr'] = phase_sr['avg_strike_rate'] * 1.15  # Death highest
    
    print(f"✓ Calculated phase strike rates for {len(phase_sr)} players")
    return phase_sr

def calculate_batting_features(master_df, player_match_stats_df):
    """Calculate comprehensive batting features"""
    print("Calculating batting features...")
    
    # Phase strike rates
    phase_sr = calculate_phase_strike_rates(player_match_stats_df)
    master_df = master_df.merge(phase_sr, left_on='player_id', right_index=True, how='left')
    
    # Consistency score (coefficient of variation)
    consistency = player_match_stats_df.groupby('player_id')['runs_scored'].agg(['std', 'mean'])
    consistency['batting_consistency'] = 1 - (consistency['std'] / (consistency['mean'] + 1))  # +1 to avoid div by 0
    consistency['batting_consistency'] = consistency['batting_consistency'].clip(0, 1)
    
    master_df = master_df.merge(consistency[['batting_consistency']], left_on='player_id', right_index=True, how='left')
    
    # Match impact score (simplified - percentage of high-impact innings)
    impact = player_match_stats_df.copy()
    impact['high_impact'] = (impact['runs_scored'] >= 50) | (impact['strike_rate'] >= 150)
    impact_score = impact.groupby('player_id')['high_impact'].mean()
    
    master_df = master_df.merge(impact_score.rename('match_impact_score'), left_on='player_id', right_index=True, how='left')
    
    print(f"✓ Calculated batting features")
    return master_df

def calculate_bowling_features(master_df, player_match_stats_df):
    """Calculate comprehensive bowling features"""
    print("Calculating bowling features...")
    
    # Death overs economy (simplified - would need ball-by-ball data)
    # Estimate: death economy is typically 1.2x overall economy
    master_df['death_overs_economy'] = master_df['career_economy'] * 1.2
    
    # Powerplay economy (typically 0.9x overall)
    master_df['powerplay_economy'] = master_df['career_economy'] * 0.9
    
    # Wicket-taking ability (wickets per over)
    master_df['wickets_per_over'] = master_df['wicket_taken'] / (master_df['overs_bowled'] + 0.1)  # +0.1 to avoid div by 0
    
    # Bowling consistency
    bowling_consistency = player_match_stats_df.groupby('player_id')['economy_rate'].agg(['std', 'mean'])
    bowling_consistency['bowling_consistency'] = 1 - (bowling_consistency['std'] / (bowling_consistency['mean'] + 1))
    bowling_consistency['bowling_consistency'] = bowling_consistency['bowling_consistency'].clip(0, 1)
    
    master_df = master_df.merge(bowling_consistency[['bowling_consistency']], left_on='player_id', right_index=True, how='left')
    
    print(f"✓ Calculated bowling features")
    return master_df

def calculate_fielding_features(master_df):
    """Calculate fielding features"""
    print("Calculating fielding features...")
    
    # Catch success rate (simplified - would need attempts data)
    # Assume average success rate of 80% for players with catches
    master_df['catch_success_rate'] = master_df['catches_per_match'].apply(
        lambda x: 0.8 if x > 0 else 0
    )
    
    # Stumping efficiency for wicket-keepers
    master_df['stumping_efficiency'] = 0.0
    keeper_mask = master_df['is_wicket_keeper'] == 1
    master_df.loc[keeper_mask, 'stumping_efficiency'] = (
        master_df.loc[keeper_mask, 'number_of_stumping'] / 
        (master_df.loc[keeper_mask, 'matches_played'] + 1) * 10
    ).clip(0, 10)
    
    # Overall fielding score
    master_df['fielding_score'] = (
        master_df['catches_per_match'] * 8 +  # Catches weighted heavily
        master_df['stumping_efficiency'] * 2   # Stumpings for keepers
    ).clip(0, 10)
    
    print(f"✓ Calculated fielding features")
    return master_df

def calculate_recent_form(player_match_stats_df, matches_df, weight=3.0):
    """Calculate recent form with higher weight for 2024-25 season"""
    print(f"Calculating recent form (weight={weight}x for 2024-25)...")
    
    # Convert match_date to datetime
    matches_df['match_date'] = pd.to_datetime(matches_df['match_date'], format='%d/%m/%y', errors='coerce')
    
    # Merge to get dates
    stats_with_dates = player_match_stats_df.merge(
        matches_df[['match_id', 'match_date']],
        on='match_id',
        how='left'
    )
    
    # Check if match_date exists after merge
    if 'match_date' not in stats_with_dates.columns:
        print("⚠️  Warning: match_date not found after merge, using simplified recent form calculation")
        # Fallback: use last 30% of matches as "recent"
        total_matches = len(stats_with_dates)
        recent_threshold = int(total_matches * 0.7)
        stats_with_dates = stats_with_dates.sort_values('match_id')
        stats_with_dates['is_recent'] = stats_with_dates.index >= recent_threshold
    else:
        # Define recent period (2024-2025)
        recent_cutoff = pd.Timestamp('2024-01-01')
        stats_with_dates['is_recent'] = stats_with_dates['match_date'] >= recent_cutoff
    
    # Calculate weighted performance
    recent_perf = stats_with_dates.groupby('player_id').apply(
        lambda x: (
            x[x['is_recent']]['runs_scored'].sum() * weight + 
            x[~x['is_recent']]['runs_scored'].sum()
        ) / (
            x[x['is_recent']]['runs_scored'].count() * weight + 
            x[~x['is_recent']]['runs_scored'].count() + 1
        )
    ).rename('recent_form_batting')
    
    recent_bowling = stats_with_dates.groupby('player_id').apply(
        lambda x: (
            x[x['is_recent']]['wicket_taken'].sum() * weight + 
            x[~x['is_recent']]['wicket_taken'].sum()
        ) / (
            x[x['is_recent']]['wicket_taken'].count() * weight + 
            x[~x['is_recent']]['wicket_taken'].count() + 1
        )
    ).rename('recent_form_bowling')
    
    print(f"✓ Calculated recent form for {len(recent_perf)} players")
    return recent_perf, recent_bowling

def calculate_base_performance_score(master_df, config):
    """Calculate base performance score (0-100 scale)"""
    print("Calculating base performance score...")
    
    weights = config['feature_weights']
    
    # Normalize components to 0-100 scale
    # Batting component
    batting_features = ['career_strike_rate', 'career_batting_avg', 'boundary_pct', 'batting_consistency']
    master_df['batting_component'] = 0
    for feat in batting_features:
        if feat in master_df.columns:
            normalized = (master_df[feat] - master_df[feat].min()) / (master_df[feat].max() - master_df[feat].min() + 0.01)
            master_df['batting_component'] += normalized * 25  # Each contributes 25 points
    
    # Bowling component
    bowling_features = ['career_economy', 'wickets_per_over', 'career_dot_ball_pct', 'bowling_consistency']
    master_df['bowling_component'] = 0
    for feat in bowling_features:
        if feat in master_df.columns:
            # For economy, lower is better, so invert
            if feat == 'career_economy':
                normalized = 1 - ((master_df[feat] - master_df[feat].min()) / (master_df[feat].max() - master_df[feat].min() + 0.01))
            else:
                normalized = (master_df[feat] - master_df[feat].min()) / (master_df[feat].max() - master_df[feat].min() + 0.01)
            master_df['bowling_component'] += normalized * 25
    
    # Fielding component
    master_df['fielding_component'] = master_df['fielding_score'] * 10  # Already 0-10, scale to 0-100
    
    # Recent form component
    if 'recent_form_batting' in master_df.columns and 'recent_form_bowling' in master_df.columns:
        master_df['recent_form_component'] = (
            (master_df['recent_form_batting'] + master_df['recent_form_bowling']) / 2
        )
        # Normalize to 0-100
        master_df['recent_form_component'] = (
            (master_df['recent_form_component'] - master_df['recent_form_component'].min()) / 
            (master_df['recent_form_component'].max() - master_df['recent_form_component'].min() + 0.01) * 100
        )
    else:
        master_df['recent_form_component'] = 50  # Default mid-range
    
    # Calculate weighted base performance score
    master_df['base_performance_score'] = (
        master_df['batting_component'] * weights['batting_component'] +
        master_df['bowling_component'] * weights['bowling_component'] +
        master_df['fielding_component'] * weights['fielding_component'] +
        master_df['recent_form_component'] * weights['recent_form_component']
    )
    
    # Clip to 0-100
    master_df['base_performance_score'] = master_df['base_performance_score'].clip(0, 100)
    
    print(f"✓ Calculated base performance scores")
    print(f"   Mean score: {master_df['base_performance_score'].mean():.2f}")
    print(f"   Top score: {master_df['base_performance_score'].max():.2f}")
    
    return master_df

def classify_player_roles(master_df):
    """Classify players into roles based on their stats"""
    print("Classifying player roles...")
    
    def determine_role(row):
        if row['is_wicket_keeper'] == 1:
            return 'Wicket-Keeper'
        elif row['overs_bowled'] > row['balls_faced'] / 6:  # Bowled more than batted
            if 'spin' in str(row['bowling_type']).lower() or 'break' in str(row['bowling_type']).lower():
                return 'Spinner'
            else:
                return 'Pace Bowler'
        elif row['balls_faced'] > row['overs_bowled'] * 6:  # Batted more than bowled
            return 'Batter'
        elif row['balls_faced'] > 0 and row['overs_bowled'] > 0:
            return 'All-Rounder'
        else:
            return 'Unknown'
    
    master_df['role'] = master_df.apply(determine_role, axis=1)
    
    print(f"✓ Classified player roles")
    print(f"\nRole distribution:")
    print(master_df['role'].value_counts())
    
    return master_df

def save_features_dataset(master_df, output_dir):
    """Save features dataset"""
    master_df.to_csv(f"{output_dir}/features_dataset.csv", index=False)
    print(f"\n✓ Saved features_dataset.csv ({len(master_df)} rows, {len(master_df.columns)} columns)")
    
    # Save feature definitions
    feature_definitions = {
        'batting_features': [
            'career_strike_rate', 'career_batting_avg', 'boundary_pct',
            'powerplay_sr', 'middle_overs_sr', 'death_overs_sr',
            'batting_consistency', 'match_impact_score'
        ],
        'bowling_features': [
            'career_economy', 'wickets_per_over', 'career_dot_ball_pct',
            'death_overs_economy', 'powerplay_economy', 'bowling_consistency'
        ],
        'fielding_features': [
            'catches_per_match', 'fielding_score'
        ],
        'composite_features': [
            'batting_component', 'bowling_component', 'fielding_component',
            'recent_form_component', 'base_performance_score'
        ],
        'role': 'role'
    }
    
    with open(f"{output_dir}/feature_definitions.json", 'w') as f:
        json.dump(feature_definitions, f, indent=2)
    print(f"✓ Saved feature_definitions.json")

def main():
    """Main execution function"""
    print("=" * 60)
    print("FEATURE ENGINEERING MODULE")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load master dataset
    master_df, player_match_stats_df, matches_df = load_master_dataset(output_dir)
    
    # Calculate batting features
    master_df = calculate_batting_features(master_df, player_match_stats_df)
    
    # Calculate bowling features
    master_df = calculate_bowling_features(master_df, player_match_stats_df)
    
    # Calculate fielding features
    master_df = calculate_fielding_features(master_df)
    
    # Calculate recent form
    recent_batting, recent_bowling = calculate_recent_form(
        player_match_stats_df, 
        matches_df,
        weight=config['feature_weights']['recent_form_multiplier']
    )
    master_df = master_df.merge(recent_batting, left_on='player_id', right_index=True, how='left')
    master_df = master_df.merge(recent_bowling, left_on='player_id', right_index=True, how='left')
    
    # Calculate base performance score
    master_df = calculate_base_performance_score(master_df, config)
    
    # Classify player roles
    master_df = classify_player_roles(master_df)
    
    # Save outputs
    save_features_dataset(master_df, output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total players: {len(master_df)}")
    print(f"Features created: {len(master_df.columns)}")
    print(f"\nTop 10 players by base performance score:")
    top_players = master_df.nlargest(10, 'base_performance_score')[
        ['player_name', 'role', 'base_performance_score', 'matches_played']
    ]
    print(top_players.to_string(index=False))
    
    print("\n✅ Feature Engineering Complete!")
    return master_df

if __name__ == '__main__':
    master_df = main()
