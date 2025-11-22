"""
Optimization Module
Select optimal squad using MILP (Mixed-Integer Linear Programming)
Respects budget, role, and nationality constraints
"""

import pandas as pd
import numpy as np
import yaml
import json
import os
from pulp import *
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_datasets(output_dir):
    """Load required datasets"""
    features_df = pd.read_csv(f"{output_dir}/features_with_valuations.csv")
    
    print(f"✓ Loaded features dataset: {len(features_df)} players")
    
    return features_df

def filter_available_players(features_df):
    """Filter to players available in auction (with base price)"""
    available = features_df[features_df['Base Price'].notna()].copy()
    
    # Fill NaN values
    available['risk_adjusted_value'] = available['risk_adjusted_value'].fillna(0)
    available['max_bid_recommended'] = available['max_bid_recommended'].fillna(available['Base Price'])
    available['adjusted_performance_score'] = available['adjusted_performance_score'].fillna(0)
    
    # Remove players with invalid data
    available = available[
        (available['risk_adjusted_value'] > 0) &
        (available['max_bid_recommended'] > 0) &
        (available['max_bid_recommended'] < 30)  # Reasonable max bid
    ].copy()
    
    print(f"✓ Available players: {len(available)}")
    print(f"  Indian: {len(available[available['nationality']=='India'])}")
    print(f"  Overseas: {len(available[available['nationality']!='India'])}")
    print(f"  Keepers: {len(available[available['is_wicket_keeper']==1])}")
    print(f"  Spinners: {len(available[available['role']=='Spinner'])}")
    
    return available

def formulate_milp_problem(available_df, config, scenario='balanced'):
    """Formulate MILP optimization problem"""
    print(f"\nFormulating MILP problem ({scenario} scenario)...")
    
    constraints_cfg = config['optimization']
    
    # Scenario-specific budgets
    if scenario == 'aggressive':
        budget = 16.05
        min_players = 2
        max_players = 4
    elif scenario == 'balanced':
        budget = 14.0
        min_players = 4
        max_players = 7
    else:  # conservative
        budget = 11.0
        min_players = 6
        max_players = 9
    
    max_overseas = constraints_cfg['max_overseas']
    min_keepers = constraints_cfg['min_keepers']
    min_spinners = constraints_cfg['min_spinners']
    
    # Create problem
    prob = LpProblem("RR_Squad_Selection", LpMaximize)
    
    # Decision variables: x[i] = 1 if player i is selected
    player_vars = {}
    for idx, row in available_df.iterrows():
        player_vars[idx] = LpVariable(f"player_{idx}", cat='Binary')
    
    # Objective: Maximize total risk-adjusted value
    prob += lpSum([
        available_df.loc[idx, 'risk_adjusted_value'] * player_vars[idx]
        for idx in player_vars.keys()
    ]), "Total_Value"
    
    # Constraint 1: Budget
    prob += lpSum([
        available_df.loc[idx, 'max_bid_recommended'] * player_vars[idx]
        for idx in player_vars.keys()
    ]) <= budget, "Budget_Constraint"
    
    # Constraint 2: Player count
    prob += lpSum([player_vars[idx] for idx in player_vars.keys()]) >= min_players, "Min_Players"
    prob += lpSum([player_vars[idx] for idx in player_vars.keys()]) <= max_players, "Max_Players"
    
    # Constraint 3: Overseas limit
    overseas_indices = available_df[available_df['nationality'] != 'India'].index
    prob += lpSum([player_vars[idx] for idx in overseas_indices if idx in player_vars]) <= max_overseas, "Max_Overseas"
    
    # Constraint 4: Minimum keepers
    keeper_indices = available_df[available_df['is_wicket_keeper'] == 1].index
    prob += lpSum([player_vars[idx] for idx in keeper_indices if idx in player_vars]) >= min_keepers, "Min_Keepers"
    
    # Constraint 5: Minimum spinners
    spinner_indices = available_df[available_df['role'] == 'Spinner'].index
    prob += lpSum([player_vars[idx] for idx in spinner_indices if idx in player_vars]) >= min_spinners, "Min_Spinners"
    
    print(f"  Variables: {len(player_vars)}")
    print(f"  Constraints: Budget ≤ ₹{budget} Cr, Players {min_players}-{max_players}, Overseas ≤ {max_overseas}")
    print(f"  Requirements: Keepers ≥ {min_keepers}, Spinners ≥ {min_spinners}")
    
    return prob, player_vars

def solve_optimization(prob, player_vars, available_df):
    """Solve MILP problem"""
    print("\nSolving MILP...")
    
    # Solve
    prob.solve(PULP_CBC_CMD(msg=0))
    
    # Check status
    status = LpStatus[prob.status]
    print(f"  Status: {status}")
    
    if status != 'Optimal':
        print(f"  ⚠️  Warning: Solution is {status}")
        return None, None
    
    # Extract selected players
    selected_indices = [idx for idx in player_vars.keys() if player_vars[idx].varValue == 1]
    selected_df = available_df.loc[selected_indices].copy()
    
    # Calculate total cost
    total_cost = selected_df['max_bid_recommended'].sum()
    total_value = selected_df['risk_adjusted_value'].sum()
    
    print(f"  ✓ Optimal solution found")
    print(f"    Players: {len(selected_df)}")
    print(f"    Total cost: ₹{total_cost:.2f} Cr")
    print(f"    Total value: {total_value:.2f}")
    print(f"    Objective value: {value(prob.objective):.2f}")
    
    return selected_df, total_cost

def generate_scenario_squads(available_df, config):
    """Generate squads for different scenarios"""
    print("\n" + "=" * 80)
    print("GENERATING SCENARIO-BASED SQUADS")
    print("=" * 80)
    
    scenarios = {}
    
    for scenario in ['aggressive', 'balanced', 'conservative']:
        print(f"\n{'='*80}")
        print(f"{scenario.upper()} SCENARIO")
        print(f"{'='*80}")
        
        # Formulate and solve
        prob, player_vars = formulate_milp_problem(available_df, config, scenario)
        selected_df, total_cost = solve_optimization(prob, player_vars, available_df)
        
        if selected_df is not None:
            scenarios[scenario] = {
                'squad': selected_df,
                'total_cost': total_cost,
                'problem': prob
            }
            
            # Show squad
            print(f"\n  Selected Squad:")
            for i, (_, player) in enumerate(selected_df.iterrows(), 1):
                print(f"    {i}. {player['player_name']:<30} ({player['role']:<15}, {player['nationality']:<10}) "
                      f"₹{player['max_bid_recommended']:>5.2f}Cr")
    
    return scenarios

def analyze_squad_balance(selected_df):
    """Analyze squad composition"""
    print("\nAnalyzing squad balance...")
    
    # Role distribution
    print(f"\n  Role Distribution:")
    role_dist = selected_df['role'].value_counts()
    for role, count in role_dist.items():
        print(f"    {role:20s}: {count}")
    
    # Nationality
    print(f"\n  Nationality:")
    nat_dist = selected_df['nationality'].value_counts()
    for nat, count in nat_dist.items():
        print(f"    {nat:20s}: {count}")
    
    # Performance stats
    print(f"\n  Performance:")
    print(f"    Avg adjusted score: {selected_df['adjusted_performance_score'].mean():.2f}")
    print(f"    Avg value index: {selected_df['risk_adjusted_value'].mean():.2f}")
    print(f"    Total matches played: {selected_df['matches_played'].sum():.0f}")

def generate_squad_report(selected_df, total_cost, output_dir):
    """Generate squad report"""
    print("\nGenerating squad report...")
    
    squad_report = {
        'squad_size': len(selected_df),
        'total_cost': float(total_cost),
        'budget_used_pct': float(total_cost / 16.05 * 100),
        'players': []
    }
    
    for _, player in selected_df.iterrows():
        player_info = {
            'name': player['player_name'],
            'role': player['role'],
            'nationality': player['nationality'],
            'base_price': float(player['Base Price']),
            'estimated_cost': float(max(player['Base Price'], player['fmv_mean'])),
            'adjusted_performance_score': float(player['adjusted_performance_score']),
            'risk_adjusted_value': float(player['risk_adjusted_value']),
            'matches_played': int(player['matches_played'])
        }
        squad_report['players'].append(player_info)
    
    with open(f"{output_dir}/optimized_squad.json", 'w') as f:
        json.dump(squad_report, f, indent=2)
    
    print(f"  ✓ Saved optimized_squad.json")
    
    # Save CSV
    selected_df[[
        'player_name', 'role', 'nationality', 'Base Price', 'fmv_mean',
        'adjusted_performance_score', 'risk_adjusted_value', 'matches_played'
    ]].to_csv(f"{output_dir}/optimized_squad.csv", index=False)
    print(f"  ✓ Saved optimized_squad.csv")
    
    return squad_report

def compare_scenarios(scenarios):
    """Compare different scenario squads"""
    print("\n" + "=" * 80)
    print("SCENARIO COMPARISON")
    print("=" * 80)
    
    comparison = []
    for scenario_name, scenario_data in scenarios.items():
        squad = scenario_data['squad']
        cost = scenario_data['total_cost']
        
        comparison.append({
            'scenario': scenario_name,
            'players': len(squad),
            'total_cost': cost,
            'budget_used_pct': cost / 16.05 * 100,
            'avg_value': squad['risk_adjusted_value'].mean(),
            'total_value': squad['risk_adjusted_value'].sum(),
            'keepers': (squad['is_wicket_keeper'] == 1).sum(),
            'spinners': (squad['role'] == 'Spinner').sum(),
            'overseas': (squad['nationality'] != 'India').sum(),
            'avg_performance': squad['adjusted_performance_score'].mean()
        })
    
    comp_df = pd.DataFrame(comparison)
    
    print(f"\n{'Scenario':<15} {'Players':<8} {'Cost':<12} {'Budget%':<10} {'AvgValue':<10} {'Keepers':<8} {'Spinners':<10}")
    print("-" * 85)
    for _, row in comp_df.iterrows():
        print(f"{row['scenario']:<15} {row['players']:<8} ₹{row['total_cost']:>7.2f}Cr {row['budget_used_pct']:>7.1f}% "
              f"{row['avg_value']:>8.1f} {row['keepers']:<8} {row['spinners']:<10}")
    
    return comp_df

def save_all_scenarios(scenarios, output_dir):
    """Save all scenario squads"""
    print("\n" + "=" * 80)
    print("SAVING SCENARIO SQUADS")
    print("=" * 80)
    
    for scenario_name, scenario_data in scenarios.items():
        squad = scenario_data['squad']
        cost = scenario_data['total_cost']
        
        # Save JSON
        squad_report = {
            'scenario': scenario_name,
            'squad_size': len(squad),
            'total_cost': float(cost),
            'budget_used_pct': float(cost / 16.05 * 100),
            'players': []
        }
        
        for _, player in squad.iterrows():
            player_info = {
                'name': player['player_name'],
                'role': player['role'],
                'nationality': player['nationality'],
                'max_bid': float(player['max_bid_recommended']),
                'adjusted_performance_score': float(player['adjusted_performance_score']),
                'risk_adjusted_value': float(player['risk_adjusted_value']),
                'is_wicket_keeper': int(player['is_wicket_keeper'])
            }
            squad_report['players'].append(player_info)
        
        with open(f"{output_dir}/optimized_squad_{scenario_name}.json", 'w') as f:
            json.dump(squad_report, f, indent=2)
        
        # Save CSV
        squad[[
            'player_name', 'role', 'nationality', 'max_bid_recommended',
            'adjusted_performance_score', 'risk_adjusted_value', 'is_wicket_keeper'
        ]].to_csv(f"{output_dir}/optimized_squad_{scenario_name}.csv", index=False)
        
        print(f"  ✓ Saved {scenario_name} scenario ({len(squad)} players, ₹{cost:.2f} Cr)")

def main():
    """Main execution function"""
    print("=" * 80)
    print("SQUAD OPTIMIZATION MODULE - MILP")
    print("=" * 80)
    
    # Load configuration
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load datasets
    features_df = load_datasets(output_dir)
    
    # Filter available players
    available_df = filter_available_players(features_df)
    
    # Generate scenario squads
    scenarios = generate_scenario_squads(available_df, config)
    
    # Compare scenarios
    comparison_df = compare_scenarios(scenarios)
    
    # Analyze balanced squad (recommended)
    if 'balanced' in scenarios:
        print("\n" + "=" * 80)
        print("RECOMMENDED SQUAD (BALANCED SCENARIO)")
        print("=" * 80)
        selected_df = scenarios['balanced']['squad']
        total_cost = scenarios['balanced']['total_cost']
        
        analyze_squad_balance(selected_df)
        
        print(f"\n  Selected Players:")
        for i, (_, player) in enumerate(selected_df.iterrows(), 1):
            print(f"    {i}. {player['player_name']:<30} ({player['role']:<15}, {player['nationality']:<10}) "
                  f"₹{player['max_bid_recommended']:>5.2f}Cr [Value: {player['risk_adjusted_value']:>6.1f}]")
    
    # Save all scenarios
    save_all_scenarios(scenarios, output_dir)
    
    # Save comparison
    comparison_df.to_csv(f"{output_dir}/scenario_comparison.csv", index=False)
    print(f"  ✓ Saved scenario_comparison.csv")
    
    print("\n" + "=" * 80)
    print("✅ OPTIMIZATION COMPLETE")
    print("=" * 80)
    print("\nRECOMMENDATION: Use BALANCED scenario as primary strategy")
    print("Have AGGRESSIVE and CONSERVATIVE as backup plans")
    
    return scenarios, comparison_df

if __name__ == '__main__':
    selected_df, squad_report = main()
