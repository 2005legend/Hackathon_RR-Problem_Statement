"""
Create FINAL SQUAD using ONLY players from the available Player List (336 players)
Ensures compliance with auction rules
"""

import pandas as pd
import numpy as np

def load_data():
    """Load all data"""
    print("="*80)
    print("CREATING FINAL SQUAD FROM AVAILABLE PLAYER LIST")
    print("="*80)
    
    # Load Player List (ONLY available players)
    player_list = pd.read_excel('RR - Player list and Instructions (1)/Rajasthan Royals - Player List and Instructions/Player List.xlsx')
    print(f"\n✓ Loaded Player List: {len(player_list)} available players")
    
    # Load cricket_data
    cricket_data = pd.read_csv('cricket_data.csv')
    cricket_data = cricket_data[cricket_data['Year'].isin(['2022', '2023', '2024'])]
    print(f"✓ Loaded cricket_data: {len(cricket_data)} records (2022-2024)")
    
    # Load valuations
    valuations = pd.read_csv('results/value_rankings_v2_corrected.csv')
    print(f"✓ Loaded valuations: {len(valuations)} players")
    
    return player_list, cricket_data, valuations

def prepare_cricket_data(cricket_data):
    """Prepare cricket data"""
    # Convert numeric columns
    numeric_cols = ['Runs_Scored', 'Wickets_Taken', 'Batting_Strike_Rate', 'Economy_Rate',
                    'Catches_Taken', 'Stumpings', 'Half_Centuries', 'Centuries', 'Sixes']
    
    for col in numeric_cols:
        cricket_data[col] = pd.to_numeric(cricket_data[col], errors='coerce').fillna(0)
    
    # Aggregate by player
    player_stats = cricket_data.groupby('Player_Name').agg({
        'Runs_Scored': 'sum',
        'Wickets_Taken': 'sum',
        'Batting_Strike_Rate': 'mean',
        'Economy_Rate': 'mean',
        'Catches_Taken': 'sum',
        'Stumpings': 'sum',
        'Half_Centuries': 'sum',
        'Centuries': 'sum',
        'Sixes': 'sum'
    }).reset_index()
    
    return player_stats

def match_and_score(player_list, player_stats, valuations):
    """Match player list with stats and valuations"""
    print("\n" + "="*80)
    print("MATCHING AND SCORING PLAYERS")
    print("="*80)
    
    # Normalize names
    player_list['player_name_normalized'] = player_list['Player Name'].str.strip().str.lower()
    player_stats['player_name_normalized'] = player_stats['Player_Name'].str.strip().str.lower()
    valuations['player_name_normalized_val'] = valuations['player_name'].str.strip().str.lower()
    
    # Match with cricket_data
    merged = player_list.merge(player_stats, on='player_name_normalized', how='left')
    
    # Match with valuations
    merged = merged.merge(
        valuations[['player_name_normalized_val', 'base_performance_score_v2', 'is_wicket_keeper',
                    'positional_multiplier', 'max_bid_adjusted', 'risk_adjusted_value_v2']],
        left_on='player_name_normalized',
        right_on='player_name_normalized_val',
        how='left'
    )
    
    print(f"✓ Matched {(~merged['Player_Name'].isna()).sum()} players with cricket_data")
    print(f"✓ Matched {(~merged['base_performance_score_v2'].isna()).sum()} players with valuations")
    
    # Fill missing values
    merged['Runs_Scored'] = merged['Runs_Scored'].fillna(0)
    merged['Wickets_Taken'] = merged['Wickets_Taken'].fillna(0)
    merged['Batting_Strike_Rate'] = merged['Batting_Strike_Rate'].fillna(0)
    merged['Economy_Rate'] = merged['Economy_Rate'].fillna(0)
    merged['base_performance_score_v2'] = merged['base_performance_score_v2'].fillna(30)
    merged['is_wicket_keeper'] = merged['is_wicket_keeper'].fillna(0)
    merged['positional_multiplier'] = merged['positional_multiplier'].fillna(1.0)
    merged['max_bid_adjusted'] = merged['max_bid_adjusted'].fillna(merged['Base Price'])
    
    # Calculate combined score
    merged['cricket_score'] = (
        (merged['Runs_Scored'] / 500) * 30 +
        (merged['Wickets_Taken'] / 20) * 30 +
        (merged['Batting_Strike_Rate'] / 150) * 20 +
        np.where(merged['Economy_Rate'] > 0, (10 - merged['Economy_Rate']).clip(0, 10) * 2, 0)
    ).clip(0, 100)
    
    merged['final_score'] = (
        merged['cricket_score'] * 0.6 +
        merged['base_performance_score_v2'] * 0.4
    )
    
    # Calculate value index
    merged['value_index'] = merged['final_score'] / (merged['max_bid_adjusted'] + 0.1)
    
    return merged

def select_best_squad(merged, budget=16.05):
    """Select best squad from available players"""
    print("\n" + "="*80)
    print("SELECTING BEST SQUAD")
    print("="*80)
    
    # Sort by value
    merged = merged.sort_values('value_index', ascending=False)
    
    squad = []
    total_cost = 0
    
    # Priority 1: Keeper (CRITICAL)
    print("\n1. Selecting KEEPER...")
    keepers = merged[
        ((merged['is_wicket_keeper'] == 1) | (merged['Stumpings'] > 0)) &
        (merged['Runs_Scored'] > 100)
    ].nlargest(5, 'value_index')
    
    if len(keepers) > 0:
        keeper = keepers.iloc[0]
        squad.append(keeper)
        total_cost += keeper['max_bid_adjusted']
        print(f"  ✓ {keeper['Player Name']} (₹{keeper['max_bid_adjusted']:.2f} Cr)")
    else:
        print("  ⚠️  No keeper found with stats, selecting from Player List...")
        # Select any keeper from list
        potential_keepers = merged[merged['Runs_Scored'] > 50].nlargest(5, 'final_score')
        if len(potential_keepers) > 0:
            keeper = potential_keepers.iloc[0]
            squad.append(keeper)
            total_cost += keeper['max_bid_adjusted']
            print(f"  ✓ {keeper['Player Name']} (₹{keeper['max_bid_adjusted']:.2f} Cr)")
    
    # Priority 2: Spinners (HIGH)
    print("\n2. Selecting SPINNERS...")
    spinners = merged[
        (merged['Wickets_Taken'] > 10) &
        (merged['Economy_Rate'] < 8.5) &
        (merged['Economy_Rate'] > 0) &
        (~merged['Player Name'].isin([s['Player Name'] for s in squad]))
    ].nlargest(10, 'value_index')
    
    for _, spinner in spinners.head(3).iterrows():
        if total_cost + spinner['max_bid_adjusted'] <= budget and len(squad) < 9:
            squad.append(spinner)
            total_cost += spinner['max_bid_adjusted']
            print(f"  ✓ {spinner['Player Name']} (₹{spinner['max_bid_adjusted']:.2f} Cr) - {int(spinner['Wickets_Taken'])}W @ Eco{spinner['Economy_Rate']:.1f}")
    
    # Priority 3: All-Rounders
    print("\n3. Selecting ALL-ROUNDERS...")
    allrounders = merged[
        (merged['Runs_Scored'] > 100) &
        (merged['Wickets_Taken'] > 5) &
        (~merged['Player Name'].isin([s['Player Name'] for s in squad]))
    ].nlargest(10, 'value_index')
    
    for _, ar in allrounders.head(2).iterrows():
        if total_cost + ar['max_bid_adjusted'] <= budget and len(squad) < 9:
            squad.append(ar)
            total_cost += ar['max_bid_adjusted']
            print(f"  ✓ {ar['Player Name']} (₹{ar['max_bid_adjusted']:.2f} Cr) - {int(ar['Runs_Scored'])}R, {int(ar['Wickets_Taken'])}W")
    
    # Priority 4: Batters
    print("\n4. Selecting BATTERS...")
    batters = merged[
        (merged['Runs_Scored'] > 200) &
        (merged['Batting_Strike_Rate'] > 120) &
        (~merged['Player Name'].isin([s['Player Name'] for s in squad]))
    ].nlargest(10, 'value_index')
    
    for _, batter in batters.head(2).iterrows():
        if total_cost + batter['max_bid_adjusted'] <= budget and len(squad) < 9:
            squad.append(batter)
            total_cost += batter['max_bid_adjusted']
            print(f"  ✓ {batter['Player Name']} (₹{batter['max_bid_adjusted']:.2f} Cr) - {int(batter['Runs_Scored'])}R @ SR{batter['Batting_Strike_Rate']:.0f}")
    
    squad_df = pd.DataFrame(squad)
    
    print(f"\n{'='*80}")
    print(f"SQUAD SELECTED: {len(squad_df)} players, ₹{total_cost:.2f} Cr")
    print(f"Budget Remaining: ₹{budget - total_cost:.2f} Cr")
    print("="*80)
    
    return squad_df, total_cost

def display_final_squad(squad_df):
    """Display final squad"""
    print("\n" + "="*80)
    print("FINAL SQUAD FOR RR (From Available Player List)")
    print("="*80)
    
    print(f"\n{'#':<4} {'Player':<30} {'Category':<10} {'Max Bid':<12} {'Score':<8} {'Recent Stats':<35}")
    print("-"*105)
    
    for i, (_, p) in enumerate(squad_df.iterrows(), 1):
        # Stats
        if p['Runs_Scored'] > 0 and p['Wickets_Taken'] > 0:
            stats = f"{int(p['Runs_Scored'])}R @ SR{p['Batting_Strike_Rate']:.0f}, {int(p['Wickets_Taken'])}W"
        elif p['Runs_Scored'] > 0:
            stats = f"{int(p['Runs_Scored'])}R @ SR{p['Batting_Strike_Rate']:.0f}"
        elif p['Wickets_Taken'] > 0:
            stats = f"{int(p['Wickets_Taken'])}W @ Eco{p['Economy_Rate']:.1f}"
        else:
            stats = "Limited data"
        
        print(f"{i:<4} {p['Player Name']:<30} {p['Category']:<10} ₹{p['max_bid_adjusted']:>9.2f}Cr "
              f"{p['final_score']:>6.1f} {stats:<35}")
    
    print("-"*105)
    print(f"{'TOTAL':<45} ₹{squad_df['max_bid_adjusted'].sum():>9.2f}Cr")
    
    # Summary
    print(f"\n{'='*80}")
    print("SQUAD SUMMARY")
    print("="*80)
    print(f"  Total Players: {len(squad_df)}")
    print(f"  Total Cost: ₹{squad_df['max_bid_adjusted'].sum():.2f} Cr")
    print(f"  Budget Remaining: ₹{16.05 - squad_df['max_bid_adjusted'].sum():.2f} Cr")
    print(f"  Indian: {(squad_df['Category'] == 'Indian').sum()}")
    print(f"  Overseas: {(squad_df['Category'] == 'Overseas').sum()}")
    print(f"  Total Runs (2022-24): {squad_df['Runs_Scored'].sum():.0f}")
    print(f"  Total Wickets (2022-24): {squad_df['Wickets_Taken'].sum():.0f}")

def save_squad(squad_df):
    """Save final squad"""
    squad_df[['Player Name', 'Base Price', 'Category', 'max_bid_adjusted', 'final_score',
              'Runs_Scored', 'Wickets_Taken', 'Batting_Strike_Rate', 'Economy_Rate']].to_csv(
        'results/FINAL_SQUAD_FROM_PLAYER_LIST.csv', index=False
    )
    print(f"\n✓ Saved results/FINAL_SQUAD_FROM_PLAYER_LIST.csv")

def main():
    """Main execution"""
    # Load data
    player_list, cricket_data, valuations = load_data()
    
    # Prepare cricket data
    player_stats = prepare_cricket_data(cricket_data)
    
    # Match and score
    merged = match_and_score(player_list, player_stats, valuations)
    
    # Select squad
    squad_df, total_cost = select_best_squad(merged)
    
    # Display
    display_final_squad(squad_df)
    
    # Save
    save_squad(squad_df)
    
    print("\n✅ FINAL SQUAD COMPLETE (Validated Against Player List)!")
    
    return squad_df

if __name__ == '__main__':
    squad_df = main()
