"""
Cricket Intelligence Module
Analyze RR-specific gaps and calculate empirical tactical boosts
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

def load_datasets(output_dir):
    """Load required datasets"""
    features_df = pd.read_csv(f"{output_dir}/features_dataset.csv")
    player_match_stats_df = pd.read_csv(f"{output_dir}/player_match_stats_clean.csv")
    matches_df = pd.read_csv(f"{output_dir}/matches_clean.csv")
    
    print(f"✓ Loaded features dataset: {len(features_df)} players")
    print(f"✓ Loaded match stats: {len(player_match_stats_df)} records")
    print(f"✓ Loaded matches: {len(matches_df)} matches")
    
    return features_df, player_match_stats_df, matches_df

def analyze_rr_squad_gaps(config):
    """Analyze RR's current squad and identify gaps"""
    print("Analyzing RR squad gaps...")
    
    # Load current squad from constraints
    with open('constraints.json', 'r') as f:
        constraints = json.load(f)
    
    current_squad = constraints['current_rr_squad']
    identified_gaps = current_squad['identified_gaps']
    
    gap_analysis = {
        'current_squad_size': current_squad['total_players'],
        'overseas_players': current_squad['overseas_players'],
        'money_spent': current_squad['money_spent'],
        'critical_gaps': identified_gaps['critical'],
        'high_priority_gaps': identified_gaps['high_priority'],
        'role_priorities': {}
    }
    
    # Assign priority weights based on gaps
    role_priorities = config['role_priorities']
    gap_analysis['role_priorities'] = role_priorities
    
    print(f"\n✓ RR Squad Analysis:")
    print(f"  Current squad: {current_squad['total_players']} players")
    print(f"  Overseas: {current_squad['overseas_players']}/8")
    print(f"  Money spent: ₹{current_squad['money_spent']} Cr")
    print(f"\n  CRITICAL GAPS:")
    for gap in identified_gaps['critical']:
        print(f"    - {gap}")
    print(f"\n  HIGH PRIORITY GAPS:")
    for gap in identified_gaps['high_priority']:
        print(f"    - {gap}")
    
    return gap_analysis

def calculate_jaipur_multipliers(player_match_stats_df, matches_df, features_df):
    """Calculate empirical Jaipur pitch advantage multipliers"""
    print("\nCalculating Jaipur pitch advantage (empirical)...")
    
    # Filter Jaipur matches
    jaipur_matches = matches_df[
        matches_df['venue_name'].str.contains('Jaipur', case=False, na=False) |
        matches_df['venue_name'].str.contains('Sawai Mansingh', case=False, na=False)
    ]
    
    print(f"  Found {len(jaipur_matches)} matches at Jaipur")
    
    if len(jaipur_matches) == 0:
        print("  ⚠️  No Jaipur matches found, using default multipliers")
        return {
            'leg_spinner': 1.15,
            'off_spinner': 1.10,
            'pace_bowler': 0.95,
            'death_bowler': 1.08
        }
    
    # Get stats at Jaipur
    jaipur_stats = player_match_stats_df[
        player_match_stats_df['match_id'].isin(jaipur_matches['match_id'])
    ]
    
    # Merge with player info to get bowling types
    jaipur_stats = jaipur_stats.merge(
        features_df[['player_id', 'bowling_type', 'role']],
        on='player_id',
        how='left'
    )
    
    # Calculate wicket rates by bowling type
    multipliers = {}
    
    # Leg-spinners
    leg_spin_jaipur = jaipur_stats[
        jaipur_stats['bowling_type'].str.contains('Leg-Break', case=False, na=False)
    ]
    leg_spin_overall = player_match_stats_df.merge(
        features_df[['player_id', 'bowling_type']],
        on='player_id',
        how='left'
    )
    leg_spin_overall = leg_spin_overall[
        leg_spin_overall['bowling_type'].str.contains('Leg-Break', case=False, na=False)
    ]
    
    if len(leg_spin_jaipur) > 50 and len(leg_spin_overall) > 100:
        jaipur_wickets_per_1000 = (leg_spin_jaipur['wicket_taken'].sum() / 
                                    (leg_spin_jaipur['overs_bowled'].sum() * 6) * 1000)
        overall_wickets_per_1000 = (leg_spin_overall['wicket_taken'].sum() / 
                                     (leg_spin_overall['overs_bowled'].sum() * 6) * 1000)
        multipliers['leg_spinner'] = jaipur_wickets_per_1000 / (overall_wickets_per_1000 + 0.01)
    else:
        multipliers['leg_spinner'] = 1.15  # Default
    
    # Off-spinners
    off_spin_jaipur = jaipur_stats[
        jaipur_stats['bowling_type'].str.contains('offbreak', case=False, na=False)
    ]
    off_spin_overall = player_match_stats_df.merge(
        features_df[['player_id', 'bowling_type']],
        on='player_id',
        how='left'
    )
    off_spin_overall = off_spin_overall[
        off_spin_overall['bowling_type'].str.contains('offbreak', case=False, na=False)
    ]
    
    if len(off_spin_jaipur) > 50 and len(off_spin_overall) > 100:
        jaipur_wickets_per_1000 = (off_spin_jaipur['wicket_taken'].sum() / 
                                    (off_spin_jaipur['overs_bowled'].sum() * 6) * 1000)
        overall_wickets_per_1000 = (off_spin_overall['wicket_taken'].sum() / 
                                     (off_spin_overall['overs_bowled'].sum() * 6) * 1000)
        multipliers['off_spinner'] = jaipur_wickets_per_1000 / (overall_wickets_per_1000 + 0.01)
    else:
        multipliers['off_spinner'] = 1.10  # Default
    
    # Pace bowlers (economy rate comparison)
    pace_jaipur = jaipur_stats[
        jaipur_stats['bowling_type'].str.contains('Fast|medium', case=False, na=False)
    ]
    pace_overall = player_match_stats_df.merge(
        features_df[['player_id', 'bowling_type']],
        on='player_id',
        how='left'
    )
    pace_overall = pace_overall[
        pace_overall['bowling_type'].str.contains('Fast|medium', case=False, na=False)
    ]
    
    if len(pace_jaipur) > 50 and len(pace_overall) > 100:
        jaipur_economy = pace_jaipur['runs_conceded'].sum() / (pace_jaipur['overs_bowled'].sum() + 0.01)
        overall_economy = pace_overall['runs_conceded'].sum() / (pace_overall['overs_bowled'].sum() + 0.01)
        # Lower economy is better, so invert the multiplier
        multipliers['pace_bowler'] = overall_economy / (jaipur_economy + 0.01)
    else:
        multipliers['pace_bowler'] = 0.95  # Default (slightly harder for pace)
    
    # Death bowlers (simplified)
    multipliers['death_bowler'] = 1.08  # Default
    
    print(f"\n  ✓ Jaipur Multipliers (Empirical):")
    for role, mult in multipliers.items():
        boost_pct = (mult - 1.0) * 100
        print(f"    {role:20s}: {mult:.3f} ({boost_pct:+.1f}%)")
    
    return multipliers

def assign_role_priorities(gap_analysis):
    """Assign priority boosts based on RR gaps"""
    print("\nAssigning role priority boosts...")
    
    role_priorities = gap_analysis['role_priorities']
    
    print(f"  ✓ Role Priority Boosts:")
    for role, boost in role_priorities.items():
        print(f"    {role:20s}: +{boost*100:.0f}%")
    
    return role_priorities

def apply_tactical_boosts(features_df, jaipur_multipliers, role_priorities):
    """Apply tactical boosts to player scores"""
    print("\nApplying tactical boosts...")
    
    # Initialize boost columns
    features_df['jaipur_boost'] = 0.0
    features_df['role_priority_boost'] = 0.0
    features_df['indian_quota_boost'] = 0.0
    
    # Apply Jaipur boost based on bowling type
    for idx, row in features_df.iterrows():
        bowling_type = str(row['bowling_type']).lower()
        
        if 'leg-break' in bowling_type or 'leg break' in bowling_type:
            features_df.at[idx, 'jaipur_boost'] = (jaipur_multipliers['leg_spinner'] - 1.0)
        elif 'offbreak' in bowling_type or 'off break' in bowling_type:
            features_df.at[idx, 'jaipur_boost'] = (jaipur_multipliers['off_spinner'] - 1.0)
        elif 'fast' in bowling_type or 'medium' in bowling_type:
            features_df.at[idx, 'jaipur_boost'] = (jaipur_multipliers['pace_bowler'] - 1.0)
    
    # Apply role priority boost
    for idx, row in features_df.iterrows():
        role = str(row['role']).lower()
        
        if row['is_wicket_keeper'] == 1:
            features_df.at[idx, 'role_priority_boost'] = role_priorities.get('keeper', 0)
        elif 'spinner' in role:
            bowling_type = str(row['bowling_type']).lower()
            if 'leg' in bowling_type:
                features_df.at[idx, 'role_priority_boost'] = role_priorities.get('leg_spinner', 0)
            else:
                features_df.at[idx, 'role_priority_boost'] = role_priorities.get('off_spinner', 0)
        elif 'all-rounder' in role:
            features_df.at[idx, 'role_priority_boost'] = role_priorities.get('all_rounder', 0)
    
    # Apply Indian quota boost (5-9% for Indian players)
    features_df.loc[features_df['nationality'] == 'India', 'indian_quota_boost'] = 0.07
    
    # Calculate total tactical boost
    features_df['total_tactical_boost'] = (
        features_df['jaipur_boost'] +
        features_df['role_priority_boost'] +
        features_df['indian_quota_boost']
    )
    
    # Calculate adjusted performance score
    features_df['adjusted_performance_score'] = (
        features_df['base_performance_score'] * (1 + features_df['total_tactical_boost'])
    )
    
    print(f"  ✓ Applied tactical boosts to {len(features_df)} players")
    print(f"    Mean boost: {features_df['total_tactical_boost'].mean()*100:.2f}%")
    print(f"    Max boost: {features_df['total_tactical_boost'].max()*100:.2f}%")
    
    # Show top boosted players
    print(f"\n  Top 10 players by tactical boost:")
    top_boosted = features_df.nlargest(10, 'total_tactical_boost')[
        ['player_name', 'role', 'bowling_type', 'nationality', 'total_tactical_boost', 'adjusted_performance_score']
    ]
    for _, player in top_boosted.iterrows():
        print(f"    {player['player_name']:30s} ({player['role']:15s}): +{player['total_tactical_boost']*100:5.1f}% → {player['adjusted_performance_score']:.2f}")
    
    return features_df

def save_outputs(features_df, gap_analysis, jaipur_multipliers, output_dir):
    """Save outputs"""
    # Save updated features dataset
    features_df.to_csv(f"{output_dir}/features_with_boosts.csv", index=False)
    print(f"\n✓ Saved features_with_boosts.csv")
    
    # Save gap analysis
    with open(f"{output_dir}/rr_gap_analysis.json", 'w') as f:
        json.dump(gap_analysis, f, indent=2)
    print(f"✓ Saved rr_gap_analysis.json")
    
    # Save Jaipur multipliers
    with open(f"{output_dir}/jaipur_multipliers.json", 'w') as f:
        json.dump(jaipur_multipliers, f, indent=2)
    print(f"✓ Saved jaipur_multipliers.json")
    
    # Save tactical boosts summary
    tactical_boosts = features_df[
        ['player_id', 'player_name', 'role', 'jaipur_boost', 
         'role_priority_boost', 'indian_quota_boost', 'total_tactical_boost',
         'base_performance_score', 'adjusted_performance_score']
    ].copy()
    tactical_boosts.to_csv(f"{output_dir}/tactical_boosts.csv", index=False)
    print(f"✓ Saved tactical_boosts.csv")

def main():
    """Main execution function"""
    print("=" * 60)
    print("CRICKET INTELLIGENCE MODULE")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load datasets
    features_df, player_match_stats_df, matches_df = load_datasets(output_dir)
    
    # Analyze RR squad gaps
    gap_analysis = analyze_rr_squad_gaps(config)
    
    # Calculate Jaipur multipliers
    jaipur_multipliers = calculate_jaipur_multipliers(
        player_match_stats_df,
        matches_df,
        features_df
    )
    
    # Assign role priorities
    role_priorities = assign_role_priorities(gap_analysis)
    
    # Apply tactical boosts
    features_df = apply_tactical_boosts(features_df, jaipur_multipliers, role_priorities)
    
    # Save outputs
    save_outputs(features_df, gap_analysis, jaipur_multipliers, output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"RR Critical Gaps: {len(gap_analysis['critical_gaps'])}")
    print(f"RR High Priority Gaps: {len(gap_analysis['high_priority_gaps'])}")
    print(f"Jaipur Multipliers Calculated: {len(jaipur_multipliers)}")
    print(f"Players with Tactical Boosts: {len(features_df)}")
    print(f"\nTop 5 players by adjusted performance score:")
    top_players = features_df.nlargest(5, 'adjusted_performance_score')[
        ['player_name', 'role', 'nationality', 'adjusted_performance_score', 'total_tactical_boost']
    ]
    for _, player in top_players.iterrows():
        print(f"  {player['player_name']:30s} ({player['role']:15s}, {player['nationality']:10s}): {player['adjusted_performance_score']:.2f} (boost: +{player['total_tactical_boost']*100:.1f}%)")
    
    print("\n✅ Cricket Intelligence Analysis Complete!")
    return features_df, gap_analysis, jaipur_multipliers

if __name__ == '__main__':
    features_df, gap_analysis, jaipur_multipliers = main()
