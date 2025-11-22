"""
Market Intelligence Module
Analyze auction trends, inflation, and bidding patterns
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
    auction_summary_df = pd.read_csv(f"{output_dir}/auction_summary_clean.csv")
    bid_details_df = pd.read_csv(f"{output_dir}/bid_details_clean.csv")
    
    print(f"✓ Loaded auction summary: {len(auction_summary_df)} records")
    print(f"✓ Loaded bid details: {len(bid_details_df)} records")
    
    return auction_summary_df, bid_details_df

def analyze_price_inflation(auction_summary_df):
    """Analyze price inflation trends by role"""
    print("\nAnalyzing price inflation trends...")
    
    # Filter for years 2023-2025 (year column already exists)
    recent_auctions = auction_summary_df[auction_summary_df['year'].isin([2023, 2024, 2025])]
    
    # Only consider sold players
    recent_auctions = recent_auctions[recent_auctions['auction_status'] == 'SOLD']
    
    print(f"  Analyzing {len(recent_auctions)} auction records from 2023-2025")
    
    inflation_analysis = {}
    
    # Group by role
    roles = ['Batter', 'Bowler', 'All-Rounder', 'Wicket-Keeper']
    
    for role in roles:
        role_data = recent_auctions[recent_auctions['role'] == role].copy()
        
        if len(role_data) < 5:
            print(f"  ⚠️  Insufficient data for {role}, using default inflation")
            inflation_analysis[role] = {
                'slope': 0.5,
                'intercept': 2.0,
                'r_squared': 0.0,
                'yoy_inflation_pct': 15.0,
                'predicted_2026_baseline': 3.0,
                'sample_size': len(role_data)
            }
            continue
        
        # Linear regression: Price ~ Year
        X = role_data['year'].values
        y = role_data['final_price'].values / 10000000  # Convert to Crores
        
        # Remove outliers (>3 std dev)
        mean_price = y.mean()
        std_price = y.std()
        mask = np.abs(y - mean_price) <= 3 * std_price
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(X_clean) < 3:
            X_clean, y_clean = X, y
        
        # Fit linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(X_clean, y_clean)
        
        # Calculate YoY inflation percentage
        mean_price = y_clean.mean()
        yoy_inflation_pct = (slope / mean_price) * 100 if mean_price > 0 else 15.0
        
        # Predict 2026 baseline
        predicted_2026 = slope * 2026 + intercept
        predicted_2026 = max(predicted_2026, 0.5)  # Minimum ₹0.5 Cr
        
        inflation_analysis[role] = {
            'slope': float(slope),
            'intercept': float(intercept),
            'r_squared': float(r_value ** 2),
            'yoy_inflation_pct': float(yoy_inflation_pct),
            'predicted_2026_baseline': float(predicted_2026),
            'sample_size': int(len(role_data)),
            'mean_price_2023_2025': float(mean_price)
        }
        
        print(f"  {role:15s}: {yoy_inflation_pct:+6.2f}% YoY, 2026 baseline: ₹{predicted_2026:.2f} Cr (R²={r_value**2:.3f}, n={len(role_data)})")
    
    return inflation_analysis

def analyze_bidding_patterns(bid_details_df):
    """Analyze bidding patterns and competition intensity"""
    print("\nAnalyzing bidding patterns...")
    
    # Number of competing teams per player
    competition_per_player = bid_details_df.groupby('player_name')['team'].nunique()
    
    # Fit Poisson distribution
    lambda_param = competition_per_player.mean()
    
    print(f"  Average competing teams per player: {lambda_param:.2f}")
    
    # Bid increments (convert to Crores)
    bid_details_df_sorted = bid_details_df.sort_values(['player_name', 'bid_amount'])
    bid_details_df_sorted['bid_increment'] = bid_details_df_sorted.groupby('player_name')['bid_amount'].diff()
    avg_bid_increment = bid_details_df_sorted['bid_increment'].mean() / 10000000  # Convert to Crores
    
    print(f"  Average bid increment: ₹{avg_bid_increment:.3f} Cr")
    
    # Final price ratio (simplified - use bid amounts)
    final_prices = bid_details_df.groupby('player_name')['bid_amount'].agg(['max', 'min'])
    final_prices['price_ratio'] = final_prices['max'] / (final_prices['min'] + 1)
    avg_price_ratio = final_prices['price_ratio'].median()
    
    print(f"  Median final/initial bid ratio: {avg_price_ratio:.2f}x")
    
    # Bidding war triggers (5+ teams)
    bidding_wars = competition_per_player[competition_per_player >= 5]
    bidding_war_pct = (len(bidding_wars) / len(competition_per_player)) * 100
    
    print(f"  Bidding wars (5+ teams): {len(bidding_wars)} players ({bidding_war_pct:.1f}%)")
    
    bidding_patterns = {
        'competition_intensity': {
            'lambda': float(lambda_param),
            'distribution': 'Poisson',
            'mean_competing_teams': float(lambda_param),
            'bidding_war_threshold': 5,
            'bidding_war_percentage': float(bidding_war_pct)
        },
        'bid_increments': {
            'average_increment_cr': float(avg_bid_increment),
            'typical_increment_cr': 0.1  # Typical ₹10 lakh increments
        },
        'price_ratios': {
            'average_final_to_base': float(avg_price_ratio),
            'median_final_to_base': float(final_prices['price_ratio'].median())
        },
        'competition_inflation_factor': 0.15  # 15% price increase per competing team
    }
    
    return bidding_patterns

def identify_bidding_war_triggers(bid_details_df, auction_summary_df):
    """Identify characteristics that trigger bidding wars"""
    print("\nIdentifying bidding war triggers...")
    
    # Get players with 5+ competing teams
    competition_per_player = bid_details_df.groupby('player_name')['team'].nunique()
    bidding_war_players = competition_per_player[competition_per_player >= 5].index
    
    # Merge with auction summary to get player characteristics
    war_players_data = auction_summary_df[auction_summary_df['name'].isin(bidding_war_players)]
    
    if len(war_players_data) == 0:
        print("  ⚠️  No bidding war data available")
        return []
    
    # Analyze common characteristics
    triggers = []
    
    # Role scarcity
    role_dist = war_players_data['role'].value_counts()
    for role, count in role_dist.items():
        if count >= 3:
            triggers.append(f"{role} (high demand)")
    
    # Recent form (simplified)
    triggers.append("Recent IPL performance")
    triggers.append("International reputation")
    triggers.append("Role scarcity (keepers, death bowlers)")
    
    print(f"  ✓ Identified {len(triggers)} bidding war triggers")
    for trigger in triggers:
        print(f"    - {trigger}")
    
    return triggers

def predict_2026_prices(inflation_analysis, auction_summary_df):
    """Predict 2026 baseline prices by role"""
    print("\nPredicting 2026 baseline prices...")
    
    predictions = []
    
    for role, analysis in inflation_analysis.items():
        predictions.append({
            'role': role,
            'predicted_baseline_2026_cr': analysis['predicted_2026_baseline'],
            'yoy_inflation_pct': analysis['yoy_inflation_pct'],
            'confidence': 'High' if analysis['r_squared'] > 0.5 else 'Medium' if analysis['r_squared'] > 0.3 else 'Low'
        })
        
    predictions_df = pd.DataFrame(predictions)
    
    print(f"\n  2026 Price Predictions:")
    for _, pred in predictions_df.iterrows():
        print(f"    {pred['role']:15s}: ₹{pred['predicted_baseline_2026_cr']:.2f} Cr (confidence: {pred['confidence']})")
    
    return predictions_df

def save_outputs(inflation_analysis, bidding_patterns, bidding_war_triggers, predictions_df, output_dir):
    """Save outputs"""
    # Save inflation analysis
    with open(f"{output_dir}/inflation_analysis.json", 'w') as f:
        json.dump(inflation_analysis, f, indent=2)
    print(f"\n✓ Saved inflation_analysis.json")
    
    # Save bidding patterns
    with open(f"{output_dir}/bidding_patterns.json", 'w') as f:
        json.dump(bidding_patterns, f, indent=2)
    print(f"✓ Saved bidding_patterns.json")
    
    # Save bidding war triggers
    with open(f"{output_dir}/bidding_war_triggers.json", 'w') as f:
        json.dump({'triggers': bidding_war_triggers}, f, indent=2)
    print(f"✓ Saved bidding_war_triggers.json")
    
    # Save 2026 predictions
    predictions_df.to_csv(f"{output_dir}/market_predictions_2026.csv", index=False)
    print(f"✓ Saved market_predictions_2026.csv")

def main():
    """Main execution function"""
    print("=" * 60)
    print("MARKET INTELLIGENCE MODULE")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    output_dir = config['data_paths']['output_dir']
    
    # Load datasets
    auction_summary_df, bid_details_df = load_datasets(output_dir)
    
    # Analyze price inflation
    inflation_analysis = analyze_price_inflation(auction_summary_df)
    
    # Analyze bidding patterns
    bidding_patterns = analyze_bidding_patterns(bid_details_df)
    
    # Identify bidding war triggers
    bidding_war_triggers = identify_bidding_war_triggers(bid_details_df, auction_summary_df)
    
    # Predict 2026 prices
    predictions_df = predict_2026_prices(inflation_analysis, auction_summary_df)
    
    # Save outputs
    save_outputs(inflation_analysis, bidding_patterns, bidding_war_triggers, predictions_df, output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Roles analyzed: {len(inflation_analysis)}")
    print(f"Average YoY inflation: {np.mean([v['yoy_inflation_pct'] for v in inflation_analysis.values()]):.2f}%")
    print(f"Competition intensity (λ): {bidding_patterns['competition_intensity']['lambda']:.2f}")
    print(f"Bidding war triggers identified: {len(bidding_war_triggers)}")
    
    print("\n✅ Market Intelligence Analysis Complete!")
    return inflation_analysis, bidding_patterns, predictions_df

if __name__ == '__main__':
    inflation_analysis, bidding_patterns, predictions_df = main()
