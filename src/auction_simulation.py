"""
Auction Simulation Module
Monte Carlo simulation to estimate auction success probabilities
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

def load_datasets(output_dir):
    """Load required datasets"""
    features_df = pd.read_csv(f"{output_dir}/features_with_valuations.csv")
    bidding_patterns = json.load(open(f"{output_dir}/bidding_patterns.json"))
    
    print(f"✓ Loaded valuations: {len(features_df)} players")
    print(f"✓ Loaded bidding patterns")
    
    return features_df, bidding_patterns

def simulate_single_auction(player_fmv_mean, player_fmv_std, max_bid, bidding_patterns):
    """Simulate a single auction scenario for a player"""
    
    # Sample market price from FMV distribution
    market_price = np.random.normal(player_fmv_mean, player_fmv_std)
    market_price = max(0.3, market_price)  # Minimum ₹0.3 Cr
    
    # Sample number of competing teams from Poisson distribution
    lambda_param = bidding_patterns['competition_intensity']['lambda']
    n_competitors = np.random.poisson(lambda_param)
    
    # Apply competition inflation
    if n_competitors > 0:
        inflation_factor = bidding_patterns['competition_inflation_factor']
        final_price = market_price * (1 + inflation_factor * n_competitors)
    else:
        final_price = market_price
    
    # Check if we win
    won = final_price <= max_bid
    
    return won, final_price

def run_monte_carlo_simulation(player_row, bidding_patterns, n_simulations=10000):
    """Run Monte Carlo simulation for a single player"""
    
    fmv_mean = player_row['fmv_mean']
    fmv_std = player_row['fmv_std']
    max_bid = player_row['max_bid_recommended']
    
    wins = 0
    winning_prices = []
    
    for _ in range(n_simulations):
        won, final_price = simulate_single_auction(
            fmv_mean, fmv_std, max_bid, bidding_patterns
        )
        
        if won:
            wins += 1
            winning_prices.append(final_price)
    
    success_probability = wins / n_simulations
    avg_winning_price = np.mean(winning_prices) if winning_prices else 0
    median_winning_price = np.median(winning_prices) if winning_prices else 0
    
    return {
        'success_probability': success_probability,
        'avg_winning_price': avg_winning_price,
        'median_winning_price': median_winning_price,
        'n_wins': wins,
        'n_simulations': n_simulations
    }

def find_optimal_bid(player_row, bidding_patterns, target_prob=0.80, n_simulations=5000):
    """Find optimal bid level to achieve target success probability"""
    
    fmv_mean = player_row['fmv_mean']
    fmv_std = player_row['fmv_std']
    
    # Test different bid levels
    bid_levels = [
        fmv_mean * 0.8,
        fmv_mean,
        fmv_mean * 1.2,
        fmv_mean * 1.5,
        fmv_mean * 2.0
    ]
    
    results = []
    for bid in bid_levels:
        wins = 0
        for _ in range(n_simulations):
            won, _ = simulate_single_auction(fmv_mean, fmv_std, bid, bidding_patterns)
            if won:
                wins += 1
        
        prob = wins / n_simulations
        results.append({'bid': bid, 'probability': prob})
        
        # If we've exceeded target, we can stop
        if prob >= target_prob:
            break
    
    # Find bid closest to target probability
    results_df = pd.DataFrame(results)
    results_df['diff'] = abs(results_df['probability'] - target_prob)
    optimal = results_df.loc[results_df['diff'].idxmin()]
    
    return optimal['bid'], optimal['probability']

def run_simulations_for_top_players(features_df, bidding_patterns, config):
    """Run Monte Carlo simulations for top N players"""
    print("\nRunning Monte Carlo simulations...")
    
    # Get top N players by risk-adjusted value
    top_n = config.get('computation', {}).get('top_N', 30)
    top_players = features_df.nlargest(top_n, 'risk_adjusted_value').copy()
    
    print(f"  Simulating for top {len(top_players)} players...")
    print(f"  Running 10,000 simulations per player...")
    
    simulation_results = []
    
    for idx, (_, player) in enumerate(top_players.iterrows()):
        # Run simulation at recommended max bid
        sim_result = run_monte_carlo_simulation(player, bidding_patterns, n_simulations=10000)
        
        # Find optimal bid for 75-85% success
        optimal_bid, optimal_prob = find_optimal_bid(player, bidding_patterns, target_prob=0.80)
        
        result = {
            'player_id': int(player['player_id']),
            'player_name': player['player_name'],
            'role': player['role'],
            'nationality': player['nationality'],
            'fmv_mean': float(player['fmv_mean']),
            'fmv_std': float(player['fmv_std']),
            'max_bid_recommended': float(player['max_bid_recommended']),
            'success_prob_at_max_bid': float(sim_result['success_probability']),
            'avg_winning_price': float(sim_result['avg_winning_price']),
            'median_winning_price': float(sim_result['median_winning_price']),
            'optimal_bid_80pct': float(optimal_bid),
            'optimal_bid_probability': float(optimal_prob),
            'risk_adjusted_value': float(player['risk_adjusted_value']),
            'is_wicket_keeper': int(player['is_wicket_keeper']),
            'base_price': float(player['Base Price']) if pd.notna(player['Base Price']) else 0.0
        }
        
        simulation_results.append(result)
        
        if (idx + 1) % 10 == 0:
            print(f"    Completed {idx + 1}/{len(top_players)} players...")
    
    print(f"  ✓ Completed simulations for {len(simulation_results)} players")
    
    return pd.DataFrame(simulation_results)

def generate_auction_probability_tables(simulation_results):
    """Generate probability tables for different bid levels"""
    print("\nGenerating auction probability tables...")
    
    probability_tables = []
    
    for _, player in simulation_results.iterrows():
        fmv_mean = player['fmv_mean']
        
        # Test multiple bid levels
        bid_levels = {
            'FMV_Mean': fmv_mean,
            'FMV_Mean_x1.2': fmv_mean * 1.2,
            'FMV_Mean_x1.5': fmv_mean * 1.5,
            'Optimal_80pct': player['optimal_bid_80pct']
        }
        
        table = {
            'player_name': player['player_name'],
            'role': player['role'],
            'fmv_mean': fmv_mean
        }
        
        for level_name, bid_amount in bid_levels.items():
            # Approximate probability (simplified)
            if bid_amount >= player['optimal_bid_80pct']:
                prob = 0.80 + (bid_amount - player['optimal_bid_80pct']) / fmv_mean * 0.1
                prob = min(prob, 0.95)
            else:
                prob = 0.80 * (bid_amount / player['optimal_bid_80pct'])
            
            table[f'{level_name}_bid'] = float(bid_amount)
            table[f'{level_name}_prob'] = float(prob)
        
        probability_tables.append(table)
    
    print(f"  ✓ Generated probability tables for {len(probability_tables)} players")
    
    return pd.DataFrame(probability_tables)

def save_outputs(simulation_results, probability_tables, output_dir):
    """Save simulation outputs"""
    
    # Save simulation results
    simulation_results.to_csv(f"{output_dir}/simulation_results.csv", index=False)
    print(f"\n✓ Saved simulation_results.csv")
    
    # Save probability tables
    probability_tables.to_csv(f"{output_dir}/auction_probability_tables.csv", index=False)
    print(f"✓ Saved auction_probability_tables.csv")
    
    # Save optimal bids
    optimal_bids = simulation_results[[
        'player_id', 'player_name', 'role', 'nationality',
        'optimal_bid_80pct', 'optimal_bid_probability',
        'success_prob_at_max_bid', 'avg_winning_price'
    ]].copy()
    optimal_bids.to_csv(f"{output_dir}/optimal_bids.csv", index=False)
    print(f"✓ Saved optimal_bids.csv")

def main():
    """Main execution function"""
    print("=" * 60)
    print("AUCTION SIMULATION MODULE")
    print("Monte Carlo Simulation (10,000 runs per player)")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load datasets
    features_df, bidding_patterns = load_datasets(output_dir)
    
    # Run simulations for top players
    simulation_results = run_simulations_for_top_players(features_df, bidding_patterns, config)
    
    # Generate probability tables
    probability_tables = generate_auction_probability_tables(simulation_results)
    
    # Save outputs
    save_outputs(simulation_results, probability_tables, output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)
    print(f"Players simulated: {len(simulation_results)}")
    print(f"Simulations per player: 10,000")
    print(f"Total simulations: {len(simulation_results) * 10000:,}")
    
    print(f"\nTop 10 Players by Success Probability:")
    print(f"{'Player':<30} {'Role':<15} {'OptBid':<10} {'Prob':<8} {'Value':<8}")
    print("-" * 75)
    
    top_10 = simulation_results.nlargest(10, 'optimal_bid_probability')[
        ['player_name', 'role', 'optimal_bid_80pct', 'optimal_bid_probability', 'risk_adjusted_value']
    ]
    for _, player in top_10.iterrows():
        print(f"{player['player_name']:<30} {player['role']:<15} "
              f"₹{player['optimal_bid_80pct']:>6.2f}Cr {player['optimal_bid_probability']:>6.1%} "
              f"{player['risk_adjusted_value']:>7.2f}")
    
    print(f"\nTop 10 Indian Wicket-Keepers (Critical Gap):")
    keepers = simulation_results[
        (simulation_results['is_wicket_keeper'] == 1) & 
        (simulation_results['nationality'] == 'India')
    ].nlargest(10, 'risk_adjusted_value')
    
    for _, player in keepers.iterrows():
        print(f"  {player['player_name']:<30} OptBid=₹{player['optimal_bid_80pct']:>5.2f}Cr "
              f"(Prob={player['optimal_bid_probability']:>5.1%}), Value={player['risk_adjusted_value']:>6.2f}")
    
    print("\n" + "=" * 60)
    print("✅ SIMULATION COMPLETE - Ready for Squad Optimization")
    print("=" * 60)
    
    return simulation_results

if __name__ == '__main__':
    simulation_results = main()
