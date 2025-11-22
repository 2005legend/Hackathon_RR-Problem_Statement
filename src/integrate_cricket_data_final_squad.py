"""
Integrate cricket_data.csv with existing analysis to form FINAL BEST SQUAD for RR
Matches players carefully and uses all available statistics
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def load_all_data():
    """Load all data sources"""
    print("="*80)
    print("LOADING ALL DATA SOURCES")
    print("="*80)
    
    # Load new cricket data
    cricket_data = pd.read_csv('cricket_data.csv')
    print(f"✓ Loaded cricket_data.csv: {len(cricket_data)} records, {cricket_data['Player_Name'].nunique()} unique players")
    
    # Load existing valuations
    valuations = pd.read_csv('results/value_rankings_v2_corrected.csv')
    print(f"✓ Loaded valuations: {len(valuations)} players")
    
    # Load RR current squad (16 retained players)
    # Based on problem statement
    rr_current_squad = [
        'Sanju Samson', 'Yashasvi Jaiswal', 'Riyan Parag', 'Dhruv Jurel',
        'Shimron Hetmyer', 'Sandeep Sharma', 'Ravichandran Ashwin',
        'Yuzvendra Chahal', 'Shubham Dubey', 'Avesh Khan',
        'Prasidh Krishna', 'Kuldeep Sen', 'Navdeep Saini',
        'Kumar Kartikeya', 'Kwena Maphaka', 'Maheesh Theekshana'
    ]
    
    print(f"✓ RR Current Squad: {len(rr_current_squad)} players")
    
    return cricket_data, valuations, rr_current_squad

def clean_cricket_data(cricket_data):
    """Clean and prepare cricket data"""
    print("\n" + "="*80)
    print("CLEANING CRICKET DATA")
    print("="*80)
    
    # Convert numeric columns
    numeric_cols = [
        'Matches_Batted', 'Not_Outs', 'Runs_Scored', 'Balls_Faced',
        'Batting_Strike_Rate', 'Centuries', 'Half_Centuries', 'Fours', 'Sixes',
        'Catches_Taken', 'Stumpings', 'Matches_Bowled', 'Balls_Bowled',
        'Runs_Conceded', 'Wickets_Taken', 'Bowling_Average', 'Economy_Rate',
        'Bowling_Strike_Rate', 'Four_Wicket_Hauls', 'Five_Wicket_Hauls'
    ]
    
    for col in numeric_cols:
        cricket_data[col] = pd.to_numeric(cricket_data[col], errors='coerce').fillna(0)
    
    # Filter to recent years (2022-2024) for relevance
    cricket_data = cricket_data[cricket_data['Year'].isin(['2022', '2023', '2024'])].copy()
    
    print(f"✓ Filtered to 2022-2024: {len(cricket_data)} records")
    
    # Aggregate by player (sum stats across years)
    agg_dict = {col: 'sum' for col in numeric_cols}
    agg_dict['Year'] = lambda x: ','.join(sorted(set(x.astype(str))))
    
    player_stats = cricket_data.groupby('Player_Name').agg(agg_dict).reset_index()
    
    # Recalculate averages and rates
    player_stats['Batting_Average'] = np.where(
        (player_stats['Matches_Batted'] - player_stats['Not_Outs']) > 0,
        player_stats['Runs_Scored'] / (player_stats['Matches_Batted'] - player_stats['Not_Outs']),
        0
    )
    
    player_stats['Batting_Strike_Rate'] = np.where(
        player_stats['Balls_Faced'] > 0,
        (player_stats['Runs_Scored'] / player_stats['Balls_Faced']) * 100,
        0
    )
    
    player_stats['Economy_Rate'] = np.where(
        player_stats['Balls_Bowled'] > 0,
        (player_stats['Runs_Conceded'] / player_stats['Balls_Bowled']) * 6,
        0
    )
    
    player_stats['Bowling_Average'] = np.where(
        player_stats['Wickets_Taken'] > 0,
        player_stats['Runs_Conceded'] / player_stats['Wickets_Taken'],
        999
    )
    
    print(f"✓ Aggregated to {len(player_stats)} unique players")
    
    return player_stats

def match_players_with_valuations(player_stats, valuations):
    """Match cricket_data players with our valuations"""
    print("\n" + "="*80)
    print("MATCHING PLAYERS")
    print("="*80)
    
    # Normalize names for matching
    player_stats['player_name_normalized'] = player_stats['Player_Name'].str.strip().str.lower()
    valuations['player_name_normalized_val'] = valuations['player_name'].str.strip().str.lower()
    
    # Merge
    merged = player_stats.merge(
        valuations,
        left_on='player_name_normalized',
        right_on='player_name_normalized_val',
        how='inner'
    )
    
    print(f"✓ Matched {len(merged)} players between cricket_data and valuations")
    
    return merged

def calculate_enhanced_scores(merged):
    """Calculate enhanced performance scores using cricket_data"""
    print("\n" + "="*80)
    print("CALCULATING ENHANCED SCORES")
    print("="*80)
    
    # Batting score (0-50 scale)
    merged['batting_score_enhanced'] = (
        (merged['Runs_Scored'] / 500) * 15 +  # Runs contribution
        (merged['Batting_Strike_Rate'] / 150) * 15 +  # SR contribution
        (merged['Half_Centuries'] * 2) +  # 50s
        (merged['Centuries'] * 5) +  # 100s
        (merged['Sixes'] / 20) * 5  # Big hitting
    ).clip(0, 50)
    
    # Bowling score (0-50 scale)
    merged['bowling_score_enhanced'] = (
        (merged['Wickets_Taken'] / 20) * 20 +  # Wickets contribution
        np.where(merged['Economy_Rate'] > 0, (10 - merged['Economy_Rate']).clip(0, 10), 0) * 2 +  # Economy
        (merged['Four_Wicket_Hauls'] * 3) +  # 4-wicket hauls
        (merged['Five_Wicket_Hauls'] * 5)  # 5-wicket hauls
    ).clip(0, 50)
    
    # Fielding score (0-10 scale)
    merged['fielding_score_enhanced'] = (
        (merged['Catches_Taken'] / 10) * 8 +
        (merged['Stumpings'] / 5) * 2
    ).clip(0, 10)
    
    # Total enhanced score (0-100 scale)
    merged['total_score_enhanced'] = (
        merged['batting_score_enhanced'] * 0.45 +
        merged['bowling_score_enhanced'] * 0.45 +
        merged['fielding_score_enhanced'] * 0.10
    )
    
    # Combine with existing base_performance_score_v2 (weighted average)
    merged['final_performance_score'] = (
        merged['total_score_enhanced'] * 0.6 +  # 60% from cricket_data
        merged['base_performance_score_v2'] * 0.4  # 40% from existing
    )
    
    print(f"✓ Enhanced scores calculated")
    print(f"  Mean enhanced score: {merged['total_score_enhanced'].mean():.1f}")
    print(f"  Mean final score: {merged['final_performance_score'].mean():.1f}")
    
    return merged

def identify_rr_gaps_with_current_squad(rr_current_squad, merged):
    """Identify what RR needs based on current squad"""
    print("\n" + "="*80)
    print("RR SQUAD GAP ANALYSIS")
    print("="*80)
    
    # Check current squad composition
    current_squad_data = merged[merged['Player_Name'].isin(rr_current_squad)]
    
    print(f"\nCurrent Squad Analysis ({len(current_squad_data)} players matched):")
    
    # Count keepers
    keepers = current_squad_data[current_squad_data['is_wicket_keeper'] == 1]
    print(f"  Keepers: {len(keepers)} (Dhruv Jurel)")
    
    # Count spinners (based on low economy and wickets)
    spinners = current_squad_data[
        (current_squad_data['Wickets_Taken'] > 5) &
        (current_squad_data['Economy_Rate'] < 8.5) &
        (current_squad_data['Economy_Rate'] > 0)
    ]
    print(f"  Spinners: {len(spinners)} (Ashwin, Chahal, etc.)")
    
    # Count pace bowlers
    pacers = current_squad_data[
        (current_squad_data['Wickets_Taken'] > 5) &
        (current_squad_data['Economy_Rate'] > 0)
    ]
    print(f"  Bowlers: {len(pacers)}")
    
    # Identify gaps
    gaps = {
        'keeper': 2 - len(keepers),  # Need 1 more
        'spinner': max(0, 3 - len(spinners)),  # Need 2-3 total
        'death_bowler': 2,  # Always need death specialists
        'middle_order': 1  # Need batting depth
    }
    
    print(f"\nGaps to Fill:")
    for role, count in gaps.items():
        if count > 0:
            print(f"  {role.upper()}: Need {count} more")
    
    return gaps

def select_best_squad(merged, gaps, budget=16.05):
    """Select best squad based on enhanced scores and gaps"""
    print("\n" + "="*80)
    print("SELECTING BEST SQUAD")
    print("="*80)
    
    # Filter to available players (not in current squad)
    rr_current = [
        'Sanju Samson', 'Yashasvi Jaiswal', 'Riyan Parag', 'Dhruv Jurel',
        'Shimron Hetmyer', 'Sandeep Sharma', 'Ravichandran Ashwin',
        'Yuzvendra Chahal', 'Shubham Dubey', 'Avesh Khan',
        'Prasidh Krishna', 'Kuldeep Sen', 'Navdeep Saini',
        'Kumar Kartikeya', 'Kwena Maphaka', 'Maheesh Theekshana'
    ]
    
    available = merged[~merged['Player_Name'].isin(rr_current)].copy()
    
    # Recalculate value index with enhanced scores
    available['value_index_final'] = available['final_performance_score'] / (available['max_bid_adjusted'] + 0.1)
    
    # Sort by value
    available = available.sort_values('value_index_final', ascending=False)
    
    # Select squad
    squad = []
    total_cost = 0
    
    # Priority 1: Keeper (CRITICAL)
    if gaps['keeper'] > 0:
        keepers = available[available['is_wicket_keeper'] == 1].nlargest(3, 'value_index_final')
        if len(keepers) > 0:
            keeper = keepers.iloc[0]
            squad.append(keeper)
            total_cost += keeper['max_bid_adjusted']
            print(f"\n✓ Selected KEEPER: {keeper['Player_Name']} (₹{keeper['max_bid_adjusted']:.2f} Cr)")
    
    # Priority 2: Spinners (HIGH)
    spinners_needed = gaps.get('spinner', 2)
    spinners = available[
        (available['positional_multiplier'] == 1.5) &
        (~available['Player_Name'].isin([s['Player_Name'] for s in squad]))
    ].nlargest(spinners_needed + 2, 'value_index_final')
    
    for _, spinner in spinners.head(spinners_needed).iterrows():
        if total_cost + spinner['max_bid_adjusted'] <= budget:
            squad.append(spinner)
            total_cost += spinner['max_bid_adjusted']
            print(f"✓ Selected SPINNER: {spinner['Player_Name']} (₹{spinner['max_bid_adjusted']:.2f} Cr)")
    
    # Priority 3: Death Bowlers (pace)
    death_bowlers = available[
        (available['Wickets_Taken'] > 5) &
        (available['Economy_Rate'] > 0) &
        (available['Economy_Rate'] < 9.5) &
        (~available['Player_Name'].isin([s['Player_Name'] for s in squad]))
    ].nlargest(5, 'value_index_final')
    
    for _, bowler in death_bowlers.head(2).iterrows():
        if total_cost + bowler['max_bid_adjusted'] <= budget and len(squad) < 9:
            squad.append(bowler)
            total_cost += bowler['max_bid_adjusted']
            print(f"✓ Selected DEATH BOWLER: {bowler['Player_Name']} (₹{bowler['max_bid_adjusted']:.2f} Cr)")
    
    # Priority 4: Middle Order Batters
    batters = available[
        (available['Runs_Scored'] > 100) &
        (available['Batting_Strike_Rate'] > 120) &
        (~available['Player_Name'].isin([s['Player_Name'] for s in squad]))
    ].nlargest(5, 'value_index_final')
    
    for _, batter in batters.head(2).iterrows():
        if total_cost + batter['max_bid_adjusted'] <= budget and len(squad) < 9:
            squad.append(batter)
            total_cost += batter['max_bid_adjusted']
            print(f"✓ Selected BATTER: {batter['Player_Name']} (₹{batter['max_bid_adjusted']:.2f} Cr)")
    
    # Convert to DataFrame
    squad_df = pd.DataFrame(squad)
    
    print(f"\n{'='*80}")
    print(f"FINAL SQUAD: {len(squad_df)} players, ₹{total_cost:.2f} Cr")
    print(f"Budget Remaining: ₹{budget - total_cost:.2f} Cr")
    print("="*80)
    
    return squad_df, total_cost

def display_final_squad(squad_df):
    """Display final squad with all details"""
    print("\n" + "="*80)
    print("FINAL BEST SQUAD FOR RR (Based on Cricket Data + ML Analysis)")
    print("="*80)
    
    print(f"\n{'#':<4} {'Player':<30} {'Role':<15} {'Max Bid':<12} {'Perf Score':<12} {'Recent Stats':<30}")
    print("-"*110)
    
    for i, (_, p) in enumerate(squad_df.iterrows(), 1):
        # Determine role
        if p['is_wicket_keeper'] == 1:
            role = "🧤 Keeper"
        elif p['positional_multiplier'] == 1.5:
            role = "🌀 Spinner"
        elif p['Wickets_Taken'] > 5:
            role = "⚡ Bowler"
        else:
            role = "🏏 Batter"
        
        # Recent stats
        if p['Runs_Scored'] > 0:
            stats = f"{int(p['Runs_Scored'])}R @ SR{p['Batting_Strike_Rate']:.0f}"
        elif p['Wickets_Taken'] > 0:
            stats = f"{int(p['Wickets_Taken'])}W @ Eco{p['Economy_Rate']:.1f}"
        else:
            stats = "All-rounder"
        
        print(f"{i:<4} {p['Player_Name']:<30} {role:<15} ₹{p['max_bid_adjusted']:>9.2f}Cr "
              f"{p['final_performance_score']:>10.1f} {stats:<30}")
    
    print("-"*110)
    print(f"{'TOTAL':<50} ₹{squad_df['max_bid_adjusted'].sum():>9.2f}Cr")
    
    # Summary
    print(f"\n{'='*80}")
    print("SQUAD SUMMARY")
    print("="*80)
    print(f"  Total Players: {len(squad_df)}")
    print(f"  Total Cost: ₹{squad_df['max_bid_adjusted'].sum():.2f} Cr")
    print(f"  Budget Remaining: ₹{16.05 - squad_df['max_bid_adjusted'].sum():.2f} Cr")
    print(f"  Avg Performance Score: {squad_df['final_performance_score'].mean():.1f}")
    print(f"  Keepers: {(squad_df['is_wicket_keeper'] == 1).sum()}")
    print(f"  Spinners: {(squad_df['positional_multiplier'] == 1.5).sum()}")
    print(f"  Total Runs (2022-24): {squad_df['Runs_Scored'].sum():.0f}")
    print(f"  Total Wickets (2022-24): {squad_df['Wickets_Taken'].sum():.0f}")

def save_final_squad(squad_df):
    """Save final squad"""
    squad_df.to_csv('results/FINAL_BEST_SQUAD_RR.csv', index=False)
    print(f"\n✓ Saved results/FINAL_BEST_SQUAD_RR.csv")

def main():
    """Main execution"""
    print("="*80)
    print("FINAL BEST SQUAD FORMATION FOR RR")
    print("Using Cricket Data + ML Analysis")
    print("="*80)
    
    # Load data
    cricket_data, valuations, rr_current_squad = load_all_data()
    
    # Clean cricket data
    player_stats = clean_cricket_data(cricket_data)
    
    # Match with valuations
    merged = match_players_with_valuations(player_stats, valuations)
    
    # Calculate enhanced scores
    merged = calculate_enhanced_scores(merged)
    
    # Identify gaps
    gaps = identify_rr_gaps_with_current_squad(rr_current_squad, merged)
    
    # Select best squad
    squad_df, total_cost = select_best_squad(merged, gaps)
    
    # Display
    display_final_squad(squad_df)
    
    # Save
    save_final_squad(squad_df)
    
    print("\n✅ FINAL BEST SQUAD COMPLETE!")
    
    return squad_df

if __name__ == '__main__':
    squad_df = main()
