"""
Squad Optimization V2 - Smart Squad Selection using V2 Valuations
Uses MILP optimization with RR's critical gaps and constraints
"""

import pandas as pd
import numpy as np
import yaml
import json
from pulp import *
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def load_constraints():
    """Load auction constraints"""
    with open('constraints.json', 'r') as f:
        return json.load(f)

def load_valuations():
    """Load V2 valuations and merge with features for additional info"""
    valuations = pd.read_csv('results/value_rankings_v2.csv')
    features = pd.read_csv('results/features_v2.csv')
    
    # Merge to get nationality and other info
    valuations = valuations.merge(
        features[['player_id', 'nationality', 'bowling_type']],
        on='player_id',
        how='left'
    )
    
    print(f"✓ Loaded {len(valuations)} players with V2 valuations")
    return valuations

def identify_rr_gaps():
    """Identify RR's critical gaps based on current squad"""
    print("\n" + "=" * 80)
    print("RR SQUAD GAP ANALYSIS")
    print("=" * 80)
    
    gaps = {
        'keeper': {
            'current': 1,  # Only Dhruv Jurel
            'needed': 2,   # Need at least 1 more
            'priority': 'CRITICAL',
            'multiplier': 2.0
        },
        'spinner': {
            'current': 1,  # Only Ravindra Jadeja
            'needed': 3,   # Need 2-3 more (Jaipur advantage)
            'priority': 'CRITICAL',
            'multiplier': 1.5
        },
        'death_bowler': {
            'current': 1,  # Sandeep Sharma
            'needed': 2,   # Need 1-2 more
            'priority': 'HIGH',
            'multiplier': 1.3
        },
        'middle_order': {
            'current': 2,  # Parag, Samson
            'needed': 3,   # Need 1 more
            'priority': 'MEDIUM',
            'multiplier': 1.2
        }
    }
    
    print("\nCritical Gaps:")
    for role, info in gaps.items():
        gap = info['needed'] - info['current']
        print(f"  {role.upper():<20}: Need {gap} more (Priority: {info['priority']})")
    
    return gaps

def filter_top_candidates(valuations, top_n=200):
    """Filter to top N candidates for optimization (computational efficiency)"""
    print(f"\n" + "=" * 80)
    print(f"FILTERING TOP {top_n} CANDIDATES")
    print("=" * 80)
    
    # Get top N by risk-adjusted value
    top_candidates = valuations.nlargest(top_n, 'risk_adjusted_value_v2').copy()
    
    print(f"  ✓ Selected top {len(top_candidates)} players")
    print(f"    Value range: {top_candidates['risk_adjusted_value_v2'].min():.1f} - {top_candidates['risk_adjusted_value_v2'].max():.1f}")
    print(f"    FMV range: ₹{top_candidates['fmv_mean_v2'].min():.2f} - ₹{top_candidates['fmv_mean_v2'].max():.2f} Cr")
    
    return top_candidates

def categorize_players(candidates):
    """Categorize players by role for constraints"""
    print("\n" + "=" * 80)
    print("CATEGORIZING PLAYERS")
    print("=" * 80)
    
    # Identify keepers
    candidates['is_keeper'] = candidates['is_wicket_keeper'] == 1
    
    # Identify spinners (need to check bowling type from features)
    # For now, use positional multiplier as proxy
    candidates['is_spinner'] = candidates['positional_multiplier'] == 1.5
    
    # Identify death bowlers (high economy control + wicket-taking)
    # For now, use performance score threshold
    candidates['is_death_bowler'] = (
        (candidates['base_performance_score_v2'] > 60) & 
        (candidates['positional_multiplier'].isin([1.3, 1.5]))
    )
    
    # Identify middle order batters
    candidates['is_middle_order'] = (
        (candidates['base_performance_score_v2'] > 55) &
        (candidates['positional_multiplier'].isin([1.0, 1.2]))
    )
    
    print(f"\n  Role Distribution in Top Candidates:")
    print(f"    Keepers:        {candidates['is_keeper'].sum()}")
    print(f"    Spinners:       {candidates['is_spinner'].sum()}")
    print(f"    Death Bowlers:  {candidates['is_death_bowler'].sum()}")
    print(f"    Middle Order:   {candidates['is_middle_order'].sum()}")
    
    return candidates

def build_optimization_model(candidates, constraints, scenario='balanced'):
    """Build MILP optimization model"""
    print("\n" + "=" * 80)
    print(f"BUILDING OPTIMIZATION MODEL - {scenario.upper()} SCENARIO")
    print("=" * 80)
    
    # Scenario-specific parameters
    scenarios = {
        'aggressive': {
            'budget_min': 14.0,
            'budget_max': 16.05,
            'squad_min': 7,
            'squad_max': 9,
            'keeper_min': 1,
            'spinner_min': 2,
            'description': 'High-value targets, larger squad'
        },
        'balanced': {
            'budget_min': 12.0,
            'budget_max': 14.0,
            'squad_min': 5,
            'squad_max': 7,
            'keeper_min': 1,
            'spinner_min': 2,
            'description': 'Balanced approach, moderate squad'
        },
        'conservative': {
            'budget_min': 9.0,
            'budget_max': 12.0,
            'squad_min': 4,
            'squad_max': 6,
            'keeper_min': 1,
            'spinner_min': 1,
            'description': 'Value picks, smaller squad'
        }
    }
    
    params = scenarios[scenario]
    print(f"\n  Scenario: {params['description']}")
    print(f"  Budget: ₹{params['budget_min']:.2f} - ₹{params['budget_max']:.2f} Cr")
    print(f"  Squad size: {params['squad_min']}-{params['squad_max']} players")
    
    # Create problem
    prob = LpProblem(f"RR_Squad_Optimization_{scenario}", LpMaximize)
    
    # Decision variables (binary: select player or not)
    player_vars = {}
    for idx, player in candidates.iterrows():
        player_vars[idx] = LpVariable(f"player_{idx}", cat='Binary')
    
    # Objective: Maximize total risk-adjusted value
    prob += lpSum([
        candidates.loc[idx, 'risk_adjusted_value_v2'] * player_vars[idx]
        for idx in player_vars
    ]), "Total_Value"
    
    # Constraint 1: Budget
    prob += lpSum([
        candidates.loc[idx, 'max_bid_v2'] * player_vars[idx]
        for idx in player_vars
    ]) <= params['budget_max'], "Budget_Max"
    
    prob += lpSum([
        candidates.loc[idx, 'max_bid_v2'] * player_vars[idx]
        for idx in player_vars
    ]) >= params['budget_min'], "Budget_Min"
    
    # Constraint 2: Squad size
    prob += lpSum([player_vars[idx] for idx in player_vars]) <= params['squad_max'], "Squad_Max"
    prob += lpSum([player_vars[idx] for idx in player_vars]) >= params['squad_min'], "Squad_Min"
    
    # Constraint 3: Overseas limit (max 1 for RR's remaining slots)
    overseas_mask = candidates['nationality'] != 'India'
    prob += lpSum([
        player_vars[idx] for idx in player_vars
        if overseas_mask.loc[idx]
    ]) <= 1, "Overseas_Limit"
    
    # Constraint 4: Role requirements
    # At least 1 keeper
    keeper_mask = candidates['is_keeper']
    prob += lpSum([
        player_vars[idx] for idx in player_vars
        if keeper_mask.loc[idx]
    ]) >= params['keeper_min'], "Keeper_Min"
    
    # At least N spinners
    spinner_mask = candidates['is_spinner']
    prob += lpSum([
        player_vars[idx] for idx in player_vars
        if spinner_mask.loc[idx]
    ]) >= params['spinner_min'], "Spinner_Min"
    
    print(f"\n  ✓ Model built with {len(player_vars)} decision variables")
    print(f"  ✓ Constraints: Budget, Squad size, Overseas limit, Role requirements")
    
    return prob, player_vars, params

def solve_optimization(prob, player_vars, candidates, params):
    """Solve optimization problem"""
    print("\n  Solving optimization...")
    
    # Solve
    prob.solve(PULP_CBC_CMD(msg=0))
    
    # Check status
    status = LpStatus[prob.status]
    print(f"  Status: {status}")
    
    if status != 'Optimal':
        print(f"  ⚠️  Warning: Solution is {status}")
        return None
    
    # Extract selected players
    selected_indices = [idx for idx in player_vars if player_vars[idx].varValue == 1]
    selected_squad = candidates.loc[selected_indices].copy()
    
    # Calculate totals
    total_value = selected_squad['risk_adjusted_value_v2'].sum()
    total_cost = selected_squad['max_bid_v2'].sum()
    squad_size = len(selected_squad)
    
    print(f"\n  ✓ Optimal solution found!")
    print(f"    Squad size: {squad_size} players")
    print(f"    Total cost: ₹{total_cost:.2f} Cr")
    print(f"    Total value: {total_value:.1f}")
    print(f"    Avg value per player: {total_value/squad_size:.1f}")
    
    return selected_squad

def analyze_squad(squad, scenario):
    """Analyze selected squad"""
    print("\n" + "=" * 80)
    print(f"SQUAD ANALYSIS - {scenario.upper()}")
    print("=" * 80)
    
    # Role distribution
    print("\n  Role Distribution:")
    print(f"    Keepers:        {squad['is_keeper'].sum()}")
    print(f"    Spinners:       {squad['is_spinner'].sum()}")
    print(f"    Death Bowlers:  {squad['is_death_bowler'].sum()}")
    print(f"    Middle Order:   {squad['is_middle_order'].sum()}")
    
    # Nationality
    indian_count = (squad['nationality'] == 'India').sum()
    overseas_count = len(squad) - indian_count
    print(f"\n  Nationality:")
    print(f"    Indian:   {indian_count}")
    print(f"    Overseas: {overseas_count}")
    
    # Budget
    total_cost = squad['max_bid_v2'].sum()
    remaining = 16.05 - total_cost
    print(f"\n  Budget:")
    print(f"    Total cost:     ₹{total_cost:.2f} Cr")
    print(f"    Remaining:      ₹{remaining:.2f} Cr")
    print(f"    Avg per player: ₹{total_cost/len(squad):.2f} Cr")
    
    # Value metrics
    total_value = squad['risk_adjusted_value_v2'].sum()
    avg_perf = squad['base_performance_score_v2'].mean()
    print(f"\n  Value Metrics:")
    print(f"    Total value:         {total_value:.1f}")
    print(f"    Avg performance:     {avg_perf:.1f}")
    print(f"    Value per Crore:     {total_value/total_cost:.1f}")
    
    return {
        'scenario': scenario,
        'squad_size': len(squad),
        'total_cost': total_cost,
        'remaining_budget': remaining,
        'total_value': total_value,
        'avg_performance': avg_perf,
        'keepers': squad['is_keeper'].sum(),
        'spinners': squad['is_spinner'].sum(),
        'indian': indian_count,
        'overseas': overseas_count
    }

def display_squad(squad, scenario):
    """Display selected squad"""
    print("\n" + "=" * 80)
    print(f"SELECTED SQUAD - {scenario.upper()}")
    print("=" * 80)
    
    # Sort by value
    squad_sorted = squad.sort_values('risk_adjusted_value_v2', ascending=False)
    
    print(f"\n  {'#':<4} {'Player':<30} {'Role':<15} {'Value':<10} {'Max Bid':<12} {'Perf':<8}")
    print("  " + "-" * 85)
    
    for i, (_, player) in enumerate(squad_sorted.iterrows(), 1):
        # Determine role
        roles = []
        if player['is_keeper']:
            roles.append('🧤Keeper')
        if player['is_spinner']:
            roles.append('🌀Spinner')
        if player['is_death_bowler']:
            roles.append('💀Death')
        if player['is_middle_order']:
            roles.append('🏏Middle')
        
        role_str = ','.join(roles) if roles else 'All-rounder'
        role_str = role_str[:13]
        
        nat_flag = "🇮🇳" if player['nationality'] == 'India' else "🌍"
        
        print(f"  {i:<4} {nat_flag}{player['player_name']:<28} {role_str:<15} "
              f"{player['risk_adjusted_value_v2']:>8.1f} ₹{player['max_bid_v2']:>9.2f}Cr "
              f"{player['base_performance_score_v2']:>6.1f}")
    
    print("  " + "-" * 85)
    print(f"  {'TOTAL':<35} {'':<15} {squad['risk_adjusted_value_v2'].sum():>8.1f} "
          f"₹{squad['max_bid_v2'].sum():>9.2f}Cr")

def save_results(all_squads, all_analyses):
    """Save optimization results"""
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    # Save each squad
    for scenario, squad in all_squads.items():
        filename = f"results/squad_{scenario}_v2.csv"
        squad.to_csv(filename, index=False)
        print(f"  ✓ Saved {filename}")
    
    # Save comparison
    comparison_df = pd.DataFrame(all_analyses)
    comparison_df.to_csv('results/squad_comparison_v2.csv', index=False)
    print(f"  ✓ Saved results/squad_comparison_v2.csv")
    
    # Save summary JSON (convert numpy types to native Python)
    summary = {
        'scenarios': [{k: int(v) if isinstance(v, (np.integer, np.int64)) else float(v) if isinstance(v, (np.floating, np.float64)) else v 
                       for k, v in analysis.items()} for analysis in all_analyses],
        'recommendation': 'balanced',  # Default recommendation
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    with open('results/squad_optimization_summary_v2.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  ✓ Saved results/squad_optimization_summary_v2.json")

def main():
    """Main execution"""
    print("=" * 80)
    print("SQUAD OPTIMIZATION V2")
    print("Smart Squad Selection using V2 Valuations")
    print("=" * 80)
    
    # Load data
    config = load_config()
    constraints = load_constraints()
    valuations = load_valuations()
    
    # Identify gaps
    gaps = identify_rr_gaps()
    
    # Filter top candidates
    top_candidates = filter_top_candidates(valuations, top_n=200)
    
    # Categorize players
    candidates = categorize_players(top_candidates)
    
    # Run optimization for all scenarios
    scenarios = ['aggressive', 'balanced', 'conservative']
    all_squads = {}
    all_analyses = []
    
    for scenario in scenarios:
        print("\n" + "=" * 80)
        print(f"SCENARIO: {scenario.upper()}")
        print("=" * 80)
        
        # Build and solve
        prob, player_vars, params = build_optimization_model(candidates, constraints, scenario)
        squad = solve_optimization(prob, player_vars, candidates, params)
        
        if squad is not None:
            # Analyze
            analysis = analyze_squad(squad, scenario)
            all_analyses.append(analysis)
            
            # Display
            display_squad(squad, scenario)
            
            # Store
            all_squads[scenario] = squad
    
    # Save results
    save_results(all_squads, all_analyses)
    
    # Final comparison
    print("\n" + "=" * 80)
    print("SCENARIO COMPARISON")
    print("=" * 80)
    
    comparison_df = pd.DataFrame(all_analyses)
    print("\n" + comparison_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("RECOMMENDATION")
    print("=" * 80)
    print("\n  Recommended Scenario: BALANCED")
    print("  Rationale:")
    print("    • Optimal balance of value and budget")
    print("    • Addresses critical gaps (keeper, spinners)")
    print("    • Leaves budget for flexibility")
    print("    • Moderate risk profile")
    
    print("\n✅ PHASE 3 COMPLETE - Squad Optimization Ready!")
    
    return all_squads, all_analyses

if __name__ == '__main__':
    all_squads, all_analyses = main()
