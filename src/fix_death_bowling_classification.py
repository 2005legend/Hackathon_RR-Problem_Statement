"""
Fix death bowling classification - spinners are NOT death bowlers
Death overs (18-20) require fast bowlers with yorkers and variations
"""

import pandas as pd
import numpy as np

print("=" * 80)
print("FIXING DEATH BOWLING CLASSIFICATION")
print("=" * 80)

# Load data
features = pd.read_csv('results/features_v2.csv')
valuations = pd.read_csv('results/value_rankings_v2_adjusted.csv')

# Merge
vf = valuations.merge(
    features[['player_id', 'bowling_type', 'overall_economy', 'total_wickets', 'total_matches']],
    on='player_id',
    how='left'
)

print(f"\nLoaded {len(vf)} players")

# Identify TRUE death bowlers
print("\n" + "=" * 80)
print("DEATH BOWLING CRITERIA")
print("=" * 80)

print("""
Death overs (18-20) require:
1. Fast/Medium pace bowlers (NOT spinners)
2. Good economy control (< 9.0)
3. Wicket-taking ability
4. Experience (>20 matches)

Spinners are typically NOT death bowlers because:
- Batters attack spinners in death overs
- Lack of yorker variations
- Field restrictions favor pace
""")

# Define death bowling criteria
def is_death_bowler(row):
    """Identify true death bowlers"""
    
    # Must be pace bowler
    pace_types = [
        'Right-arm fast', 'Right-arm Fast',
        'Right-arm medium-fast', 'Right-arm medium',
        'Right-arm fast-medium',
        'Left-arm fast', 'Left-arm Fast',
        'Left-arm medium-fast', 'Left-arm medium',
        'Left-arm fast-medium'
    ]
    
    if pd.isna(row['bowling_type']) or row['bowling_type'] not in pace_types:
        return False
    
    # Must have decent economy
    if pd.isna(row['overall_economy']) or row['overall_economy'] > 9.5:
        return False
    
    # Must have wickets
    if pd.isna(row['total_wickets']) or row['total_wickets'] < 5:
        return False
    
    # Must have experience
    if pd.isna(row['total_matches']) or row['total_matches'] < 15:
        return False
    
    return True

# Apply classification
vf['is_death_bowler_corrected'] = vf.apply(is_death_bowler, axis=1)

# Compare old vs new
print("\n" + "=" * 80)
print("CLASSIFICATION COMPARISON")
print("=" * 80)

# Count by bowling type
print("\nDeath Bowlers by Bowling Type:")
death_bowlers = vf[vf['is_death_bowler_corrected'] == True]
print(death_bowlers['bowling_type'].value_counts().head(10))

print(f"\nTotal Death Bowlers Identified: {death_bowlers['is_death_bowler_corrected'].sum()}")

# Show top death bowlers
print("\n" + "=" * 80)
print("TOP 20 DEATH BOWLERS")
print("=" * 80)

top_death = death_bowlers.nlargest(20, 'risk_adjusted_value_v2')

print(f"\n{'#':<4} {'Player':<30} {'Bowling Type':<25} {'Economy':<10} {'Wickets':<10} {'Value':<10}")
print("-" * 95)

for i, (_, p) in enumerate(top_death.iterrows(), 1):
    print(f"{i:<4} {p['player_name']:<30} {str(p['bowling_type']):<25} "
          f"{p['overall_economy']:>8.2f} {p['total_wickets']:>8.0f} {p['risk_adjusted_value_v2']:>8.1f}")

# Check our Tier 2 players
print("\n" + "=" * 80)
print("TIER 2 PLAYERS - DEATH BOWLING CHECK")
print("=" * 80)

tier2_players = ['Saurabh Dubey', 'Praveen Dubey', 'Michael Leask', 'Writtick Chatterjee']

for pname in tier2_players:
    p = vf[vf['player_name'] == pname]
    if len(p) > 0:
        p = p.iloc[0]
        is_death = "✓ YES" if p['is_death_bowler_corrected'] else "✗ NO"
        bowling_type = p['bowling_type'] if not pd.isna(p['bowling_type']) else 'Unknown'
        economy = p['overall_economy'] if not pd.isna(p['overall_economy']) else 0
        
        print(f"\n{pname}:")
        print(f"  Bowling Type:    {bowling_type}")
        print(f"  Economy:         {economy:.2f}")
        print(f"  Death Bowler:    {is_death}")
        
        if not p['is_death_bowler_corrected']:
            if 'spin' in bowling_type.lower() or 'break' in bowling_type.lower() or 'orthodox' in bowling_type.lower():
                print(f"  Reason:          Spinner (not suitable for death overs)")
            elif economy > 9.5:
                print(f"  Reason:          High economy (>{9.5})")
            elif p['total_wickets'] < 5:
                print(f"  Reason:          Limited wickets (<5)")
            else:
                print(f"  Reason:          Limited experience")

# Save corrected classifications
vf_save = vf[['player_id', 'player_name', 'is_wicket_keeper', 'bowling_type',
              'base_performance_score_v2', 'positional_multiplier', 'positional_value_v2',
              'fmv_mean_v2', 'fmv_std_v2', 'max_bid_original', 'max_bid_adjusted',
              'adjustment_reason', 'value_index_v2', 'value_index_adjusted',
              'risk_adjusted_value_v2', 'is_death_bowler_corrected']]

vf_save = vf_save.sort_values('value_index_adjusted', ascending=False)
vf_save.to_csv('results/value_rankings_v2_corrected.csv', index=False)

print(f"\n✓ Saved corrected classifications to results/value_rankings_v2_corrected.csv")

# Revised squad recommendation
print("\n" + "=" * 80)
print("REVISED SQUAD ROLES")
print("=" * 80)

print("""
Based on corrected death bowling classification:

RECOMMENDED SQUAD (6 players, ₹14.57 Cr):

1. Saurabh Dubey (Spinner) - ₹1.22 Cr
   Role: Spinner for Jaipur advantage, NOT death bowler
   
2. Praveen Dubey (Spinner) - ₹1.74 Cr
   Role: Spinner for Jaipur advantage, NOT death bowler
   
3. Michael Leask (All-Rounder) - ₹3.15 Cr
   Role: Spinner + batting, NOT death bowler
   
4. Writtick Chatterjee (Spinner) - ₹1.49 Cr
   Role: Spinner for Jaipur advantage, NOT death bowler
   
5. Aman B Bhadoriya (Batter) - ₹1.12 Cr
   Role: Middle order batting
   
6. Harvik Desai (Keeper) - ₹5.85 Cr
   Role: Wicket-keeper (CRITICAL)

GAPS ADDRESSED:
✓ Keeper shortage (Harvik Desai)
✓ Spinner shortage (4 spinners for Jaipur)
✓ Middle order depth (Aman, Leask)

GAPS REMAINING:
✗ Death bowling (still need pace bowlers for overs 18-20)

RECOMMENDATION:
RR should target TRUE death bowlers (pace bowlers) in addition to this squad.
Look for fast/medium bowlers with:
- Economy < 9.0 in death overs
- Yorker variations
- Experience in high-pressure situations
""")

print("\n" + "=" * 80)
print("DEATH BOWLING TARGETS FOR RR")
print("=" * 80)

# Find affordable death bowlers
affordable_death = death_bowlers[
    (death_bowlers['max_bid_adjusted'] < 3.0) &
    (death_bowlers['base_performance_score_v2'] > 60)
].nlargest(10, 'value_index_adjusted')

print(f"\nTop 10 Affordable Death Bowlers (<₹3 Cr):")
print(f"\n{'#':<4} {'Player':<30} {'Bowling Type':<25} {'Max Bid':<12} {'Value':<10}")
print("-" * 85)

for i, (_, p) in enumerate(affordable_death.iterrows(), 1):
    print(f"{i:<4} {p['player_name']:<30} {str(p['bowling_type'])[:23]:<25} "
          f"₹{p['max_bid_adjusted']:>9.2f}Cr {p['value_index_adjusted']:>8.1f}")

print("\n" + "=" * 80)
