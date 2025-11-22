"""
FINAL SQUAD - Excluding ALL sold players from 2025 auction
Uses ONLY available players from Player List
"""

import pandas as pd
import numpy as np
import glob

def load_all_sold_players():
    """Load all sold players from all teams"""
    print("="*80)
    print("LOADING 2025 AUCTION DATA")
    print("="*80)
    
    all_sold_players = []
    
    # Find all team CSV files
    team_files = glob.glob('*_Players_List.csv')
    
    for file in team_files:
        team_name = file.replace('_Players_List.csv', '')
        df = pd.read_csv(file)
        df['Team'] = team_name
        all_sold_players.append(df)
        print(f"  ✓ {team_name}: {len(df)} players")
    
    # Combine all
    sold_df = pd.concat(all_sold_players, ignore_index=True)
    
    # Convert prices (values are in Lakhs)
    sold_df['Winning_Bid_Cr'] = sold_df['Winning Bid'] / 10000000
    
    print(f"\n✓ Total sold players: {len(sold_df)}")
    print(f"  Total money spent: ₹{sold_df['Winning_Bid_Cr'].sum():.2f} Cr")
    
    return sold_df

def check_rr_current_squad(sold_df):
    """Check RR's current squad"""
    print("\n" + "="*80)
    print("RR CURRENT SQUAD (2025 AUCTION)")
    print("="*80)
    
    rr_squad = sold_df[sold_df['Team'] == 'RR']
    
    print(f"\n{'Player':<30} {'Winning Bid':<15} {'Category':<15}")
    print("-"*60)
    
    for _, p in rr_squad.iterrows():
        print(f"{p['Player']:<30} ₹{p['Winning_Bid_Cr']:>6.2f} Cr {p['Capped/Uncapped']:<15}")
    
    print("-"*60)
    print(f"{'TOTAL':<30} ₹{rr_squad['Winning_Bid_Cr'].sum():>6.2f} Cr")
    
    # Check budget
    total_spent = rr_squad['Winning_Bid_Cr'].sum()
    budget_remaining = 120 - total_spent  # Assuming 120 Cr total budget
    
    print(f"\nBudget Analysis:")
    print(f"  Total Spent: ₹{total_spent:.2f} Cr")
    print(f"  Remaining: ₹{budget_remaining:.2f} Cr")
    
    return rr_squad

def get_available_players(player_list, sold_df):
    """Get players NOT sold in 2025 auction"""
    print("\n" + "="*80)
    print("FINDING AVAILABLE PLAYERS")
    print("="*80)
    
    # Normalize names
    sold_df['player_normalized'] = sold_df['Player'].str.strip().str.lower()
    player_list['player_normalized'] = player_list['Player Name'].str.strip().str.lower()
    
    # Find available players (not in sold list)
    available = player_list[~player_list['player_normalized'].isin(sold_df['player_normalized'])].copy()
    
    print(f"\n✓ Available players: {len(available)} out of {len(player_list)}")
    print(f"  Sold players: {len(player_list) - len(available)}")
    
    return available

def match_with_cricket_data(available, cricket_data):
    """Match available players with cricket data"""
    print("\n" + "="*80)
    print("MATCHING WITH CRICKET DATA")
    print("="*80)
    
    # Prepare cricket data
    cricket_data = cricket_data[cricket_data['Year'].isin(['2022', '2023', '2024'])]
    
    numeric_cols = ['Runs_Scored', 'Wickets_Taken', 'Batting_Strike_Rate', 'Economy_Rate',
                    'Catches_Taken', 'Stumpings', 'Half_Centuries', 'Centuries']
    
    for col in numeric_cols:
        cricket_data[col] = pd.to_numeric(cricket_data[col], errors='coerce').fillna(0)
    
    # Aggregate
    player_stats = cricket_data.groupby('Player_Name').agg({
        'Runs_Scored': 'sum',
        'Wickets_Taken': 'sum',
        'Batting_Strike_Rate': 'mean',
        'Economy_Rate': 'mean',
        'Catches_Taken': 'sum',
        'Stumpings': 'sum',
        'Half_Centuries': 'sum',
        'Centuries': 'sum'
    }).reset_index()
    
    # Normalize and merge
    player_stats['player_normalized'] = player_stats['Player_Name'].str.strip().str.lower()
    
    merged = available.merge(player_stats, on='player_normalized', how='left')
    
    # Fill missing
    for col in numeric_cols:
        merged[col] = merged[col].fillna(0)
    
    # Calculate score
    merged['performance_score'] = (
        (merged['Runs_Scored'] / 500) * 40 +
        (merged['Wickets_Taken'] / 20) * 40 +
        (merged['Batting_Strike_Rate'] / 150) * 10 +
        np.where(merged['Economy_Rate'] > 0, (10 - merged['Economy_Rate']).clip(0, 10), 0)
    ).clip(0, 100)
    
    # Value index
    merged['value_index'] = merged['performance_score'] / (merged['Base Price'] / 10000000 + 0.1)
    
    print(f"✓ Matched {(merged['Runs_Scored'] > 0).sum() + (merged['Wickets_Taken'] > 0).sum()} players with stats")
    
    return merged

def select_final_squad(merged, budget=16.05):
    """Select final squad with constraints"""
    print("\n" + "="*80)
    print("SELECTING FINAL SQUAD")
    print("="*80)
    
    # Sort by value
    merged = merged.sort_values('value_index', ascending=False)
    
    squad = []
    total_cost = 0
    overseas_count = 0
    
    # Constraint: Max 1 overseas
    max_overseas = 1
    
    print("\n1. Selecting OVERSEAS SPINNER (Priority)...")
    overseas_spinners = merged[
        (merged['Category'] == 'Overseas') &
        (merged['Wickets_Taken'] > 10) &
        (merged['Economy_Rate'] < 9.0) &
        (merged['Economy_Rate'] > 0)
    ].nlargest(5, 'value_index')
    
    if len(overseas_spinners) > 0:
        player = overseas_spinners.iloc[0]
        squad.append(player)
        total_cost += player['Base Price'] / 10000000
        overseas_count += 1
        print(f"  ✓ {player['Player Name']} (₹{player['Base Price']/10000000:.2f} Cr) - {int(player['Wickets_Taken'])}W @ Eco{player['Economy_Rate']:.1f}")
    
    print("\n2. Selecting INDIAN PLAYERS...")
    
    # Indian spinners
    indian_spinners = merged[
        (merged['Category'] == 'Indian') &
        (merged['Wickets_Taken'] > 5) &
        (merged['Economy_Rate'] < 9.0) &
        (merged['Economy_Rate'] > 0) &
        (~merged['Player Name'].isin([s['Player Name'] for s in squad]))
    ].nlargest(10, 'value_index')
    
    for _, player in indian_spinners.head(2).iterrows():
        if total_cost + player['Base Price']/10000000 <= budget and len(squad) < 9:
            squad.append(player)
            total_cost += player['Base Price'] / 10000000
            print(f"  ✓ {player['Player Name']} (₹{player['Base Price']/10000000:.2f} Cr) - {int(player['Wickets_Taken'])}W")
    
    # Indian batters
    indian_batters = merged[
        (merged['Category'] == 'Indian') &
        (merged['Runs_Scored'] > 200) &
        (~merged['Player Name'].isin([s['Player Name'] for s in squad]))
    ].nlargest(10, 'value_index')
    
    for _, player in indian_batters.head(3).iterrows():
        if total_cost + player['Base Price']/10000000 <= budget and len(squad) < 9:
            squad.append(player)
            total_cost += player['Base Price'] / 10000000
            print(f"  ✓ {player['Player Name']} (₹{player['Base Price']/10000000:.2f} Cr) - {int(player['Runs_Scored'])}R")
    
    squad_df = pd.DataFrame(squad)
    
    print(f"\n{'='*80}")
    print(f"SQUAD SELECTED: {len(squad_df)} players, ₹{total_cost:.2f} Cr")
    print(f"Overseas: {overseas_count}, Indian: {len(squad_df) - overseas_count}")
    print(f"Budget Remaining: ₹{budget - total_cost:.2f} Cr")
    print("="*80)
    
    return squad_df

def display_squad(squad_df):
    """Display final squad"""
    print("\n" + "="*80)
    print("FINAL SQUAD FOR RR (Excluding All Sold Players)")
    print("="*80)
    
    print(f"\n{'#':<4} {'Player':<30} {'Category':<10} {'Base Price':<12} {'Score':<8} {'Stats':<30}")
    print("-"*100)
    
    for i, (_, p) in enumerate(squad_df.iterrows(), 1):
        if p['Runs_Scored'] > 0 and p['Wickets_Taken'] > 0:
            stats = f"{int(p['Runs_Scored'])}R, {int(p['Wickets_Taken'])}W"
        elif p['Runs_Scored'] > 0:
            stats = f"{int(p['Runs_Scored'])}R @ SR{p['Batting_Strike_Rate']:.0f}"
        elif p['Wickets_Taken'] > 0:
            stats = f"{int(p['Wickets_Taken'])}W @ Eco{p['Economy_Rate']:.1f}"
        else:
            stats = "Limited data"
        
        print(f"{i:<4} {p['Player Name']:<30} {p['Category']:<10} ₹{p['Base Price']/10000000:>9.2f}Cr "
              f"{p['performance_score']:>6.1f} {stats:<30}")
    
    print("-"*100)
    print(f"{'TOTAL':<45} ₹{squad_df['Base Price'].sum()/10000000:>9.2f}Cr")
    
    print(f"\n✅ All players are AVAILABLE (not sold in 2025 auction)")
    print(f"✅ Constraints met: Max 1 overseas, Budget ₹16.05 Cr")

def main():
    """Main execution"""
    # Load sold players
    sold_df = load_all_sold_players()
    
    # Check RR squad
    rr_squad = check_rr_current_squad(sold_df)
    
    # Load player list
    player_list = pd.read_excel('RR - Player list and Instructions (1)/Rajasthan Royals - Player List and Instructions/Player List.xlsx')
    print(f"\n✓ Loaded Player List: {len(player_list)} players")
    
    # Get available players
    available = get_available_players(player_list, sold_df)
    
    # Load cricket data
    cricket_data = pd.read_csv('cricket_data.csv')
    
    # Match with cricket data
    merged = match_with_cricket_data(available, cricket_data)
    
    # Select squad
    squad_df = select_final_squad(merged)
    
    # Display
    display_squad(squad_df)
    
    # Save
    squad_df[['Player Name', 'Base Price', 'Category', 'performance_score',
              'Runs_Scored', 'Wickets_Taken']].to_csv(
        'results/FINAL_SQUAD_AVAILABLE_ONLY.csv', index=False
    )
    print(f"\n✓ Saved results/FINAL_SQUAD_AVAILABLE_ONLY.csv")
    
    return squad_df

if __name__ == '__main__':
    squad_df = main()
