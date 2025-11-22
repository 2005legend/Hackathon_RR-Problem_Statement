"""
Smart Squad Selection
Role-aware selection that prioritizes RR's critical gaps
"""

import pandas as pd
import json

def load_data():
    """Load all required data"""
    features_df = pd.read_csv('results/features_with_valuations.csv')
    gap_analysis = json.load(open('results/rr_gap_analysis.json'))
    
    return features_df, gap_analysis

def create_role_specific_shortlists(features_df, gap_analysis):
    """Create shortlists for each critical role"""
    print("=" * 80)
    print("CREATING ROLE-SPECIFIC SHORTLISTS")
    print("=" * 80)
    
    shortlists = {}
    
    # CRITICAL: Indian Wicket-Keepers
    print("\n1. INDIAN WICKET-KEEPERS (CRITICAL GAP):")
    keepers = features_df[
        (features_df['role'] == 'Wicket-Keeper') & 
        (features_df['nationality'] == 'India')
    ].copy()
    
    # Sort by adjusted performance score (not value index!)
    keepers = keepers.sort_values('adjusted_performance_score', ascending=False)
    
    print(f"   Total Indian keepers: {len(keepers)}")
    print(f"   Top 15 by Performance Score:")
    print(f"   {'Rank':<6} {'Player':<30} {'Score':<8} {'FMV':<10} {'Value':<8} {'Base':<10}")
    print("   " + "-" * 75)
    
    for idx, (_, player) in enumerate(keepers.head(15).iterrows(), 1):
        print(f"   {idx:<6} {player['player_name']:<30} {player['adjusted_performance_score']:>6.1f}  "
              f"₹{player['fmv_mean']:>6.2f}Cr {player['value_index']:>6.1f}  ₹{player['Base Price']:>6.2f}Cr")
    
    shortlists['indian_keepers'] = keepers.head(20)
    
    # CRITICAL: Indian Spinners
    print("\n2. INDIAN SPINNERS (CRITICAL GAP):")
    spinners = features_df[
        (features_df['role'] == 'Spinner') & 
        (features_df['nationality'] == 'India')
    ].copy()
    
    spinners = spinners.sort_values('adjusted_performance_score', ascending=False)
    
    print(f"   Total Indian spinners: {len(spinners)}")
    print(f"   Top 15 by Performance Score:")
    print(f"   {'Rank':<6} {'Player':<30} {'Type':<20} {'Score':<8} {'FMV':<10}")
    print("   " + "-" * 80)
    
    for idx, (_, player) in enumerate(spinners.head(15).iterrows(), 1):
        bowling_type = str(player['bowling_type'])[:18] if pd.notna(player['bowling_type']) else 'Unknown'
        print(f"   {idx:<6} {player['player_name']:<30} {bowling_type:<20} {player['adjusted_performance_score']:>6.1f}  "
              f"₹{player['fmv_mean']:>6.2f}Cr")
    
    shortlists['indian_spinners'] = spinners.head(20)
    
    # HIGH PRIORITY: Indian Death Bowlers
    print("\n3. INDIAN DEATH BOWLERS (HIGH PRIORITY):")
    death_bowlers = features_df[
        (features_df['nationality'] == 'India') &
        (features_df['death_overs_economy'] > 0) &
        (features_df['wickets_per_over'] > 0.05)
    ].copy()
    
    death_bowlers = death_bowlers.sort_values('adjusted_performance_score', ascending=False)
    
    print(f"   Total candidates: {len(death_bowlers)}")
    print(f"   Top 10:")
    for idx, (_, player) in enumerate(death_bowlers.head(10).iterrows(), 1):
        print(f"   {idx}. {player['player_name']:<30} (Score: {player['adjusted_performance_score']:.1f}, "
              f"FMV: ₹{player['fmv_mean']:.2f}Cr)")
    
    shortlists['death_bowlers'] = death_bowlers.head(15)
    
    # HIGH PRIORITY: Indian Middle-Order Batters
    print("\n4. INDIAN MIDDLE-ORDER BATTERS (HIGH PRIORITY):")
    middle_order = features_df[
        (features_df['role'] == 'Batter') &
        (features_df['nationality'] == 'India') &
        (features_df['career_batting_avg'] > 20)
    ].copy()
    
    middle_order = middle_order.sort_values('adjusted_performance_score', ascending=False)
    
    print(f"   Total candidates: {len(middle_order)}")
    print(f"   Top 10:")
    for idx, (_, player) in enumerate(middle_order.head(10).iterrows(), 1):
        print(f"   {idx}. {player['player_name']:<30} (Score: {player['adjusted_performance_score']:.1f}, "
              f"Avg: {player['career_batting_avg']:.1f})")
    
    shortlists['middle_order'] = middle_order.head(15)
    
    # VALUE PICKS: High value index players
    print("\n5. VALUE PICKS (Best Value-for-Money):")
    value_picks = features_df[
        (features_df['nationality'] == 'India') &
        (features_df['fmv_mean'] < 3.0) &  # Affordable
        (features_df['value_index'] > 15)   # Good value
    ].copy()
    
    value_picks = value_picks.sort_values('risk_adjusted_value', ascending=False)
    
    print(f"   Total candidates: {len(value_picks)}")
    print(f"   Top 10:")
    for idx, (_, player) in enumerate(value_picks.head(10).iterrows(), 1):
        print(f"   {idx}. {player['player_name']:<30} ({player['role']:<15}) "
              f"Value={player['value_index']:.1f}, FMV=₹{player['fmv_mean']:.2f}Cr")
    
    shortlists['value_picks'] = value_picks.head(20)
    
    return shortlists

def create_priority_squad_recommendations(shortlists):
    """Create squad recommendations based on priorities"""
    print("\n" + "=" * 80)
    print("RECOMMENDED SQUAD TARGETS")
    print("=" * 80)
    
    print("\nPRIORITY 1 - MUST HAVE (Critical Gaps):")
    print("  A. Indian Wicket-Keeper:")
    for idx, (_, player) in enumerate(shortlists['indian_keepers'].head(3).iterrows(), 1):
        print(f"     {idx}. {player['player_name']:<30} Max Bid: ₹{player['max_bid_recommended']:.2f} Cr")
    
    print("\n  B. Indian Spinner:")
    for idx, (_, player) in enumerate(shortlists['indian_spinners'].head(3).iterrows(), 1):
        bowling_type = str(player['bowling_type'])[:25] if pd.notna(player['bowling_type']) else 'Unknown'
        print(f"     {idx}. {player['player_name']:<30} ({bowling_type}) Max Bid: ₹{player['max_bid_recommended']:.2f} Cr")
    
    print("\nPRIORITY 2 - HIGHLY RECOMMENDED:")
    print("  C. Death Bowler:")
    for idx, (_, player) in enumerate(shortlists['death_bowlers'].head(2).iterrows(), 1):
        print(f"     {idx}. {player['player_name']:<30} Max Bid: ₹{player['max_bid_recommended']:.2f} Cr")
    
    print("\n  D. Middle-Order Batter:")
    for idx, (_, player) in enumerate(shortlists['middle_order'].head(2).iterrows(), 1):
        print(f"     {idx}. {player['player_name']:<30} Max Bid: ₹{player['max_bid_recommended']:.2f} Cr")
    
    print("\nPRIORITY 3 - VALUE ADDITIONS:")
    print("  E. Best Value Picks (fill remaining slots):")
    for idx, (_, player) in enumerate(shortlists['value_picks'].head(5).iterrows(), 1):
        print(f"     {idx}. {player['player_name']:<30} ({player['role']:<15}) Max Bid: ₹{player['max_bid_recommended']:.2f} Cr")

def save_shortlists(shortlists):
    """Save shortlists to files"""
    for role, df in shortlists.items():
        df.to_csv(f"results/shortlist_{role}.csv", index=False)
        print(f"✓ Saved shortlist_{role}.csv ({len(df)} players)")

def main():
    """Main execution"""
    print("=" * 80)
    print("SMART SQUAD SELECTION - ROLE-AWARE APPROACH")
    print("=" * 80)
    
    # Load data
    features_df, gap_analysis = load_data()
    
    # Create role-specific shortlists
    shortlists = create_role_specific_shortlists(features_df, gap_analysis)
    
    # Create recommendations
    create_priority_squad_recommendations(shortlists)
    
    # Save shortlists
    print("\n" + "=" * 80)
    print("SAVING SHORTLISTS")
    print("=" * 80)
    save_shortlists(shortlists)
    
    print("\n" + "=" * 80)
    print("✅ SMART SELECTION COMPLETE")
    print("=" * 80)
    print("\nNEXT STEPS:")
    print("1. Review shortlists for each role")
    print("2. Run optimization with role constraints")
    print("3. Generate final auction playbook")

if __name__ == '__main__':
    main()
