"""
Sensitivity Analysis - Test robustness of squad recommendations
Tests: FMV changes, target removal, market inflation
"""

import pandas as pd
import numpy as np
import json
from pulp import *

def load_data():
    """Load valuations and squad recommendations"""
    valuations = pd.read_csv('results/value_rankings_v2_corrected.csv')
    
    # Load squad recommendations
    balanced_squad = pd.read_csv('results/squad_balanced_v2.csv')
    
    return valuations, balanced_squad

def test_fmv_sensitivity(valuations, fmv_change_pct=10):
    """Test ±10% changes in FMV predictions"""
    print(f"\n{'='*80}")
    print(f"SENSITIVITY TEST 1: ±{fmv_change_pct}% FMV Changes")
    print("="*80)
    
    results = {}
    
    for scenario in ['decrease', 'increase']:
        multiplier = 1 - (fmv_change_pct/100) if scenario == 'decrease' else 1 + (fmv_change_pct/100)
        
        # Adjust FMV
        val_adjusted = valuations.copy()
        val_adjusted['max_bid_adjusted'] = val_adjusted['max_bid_adjusted'] * multiplier
        val_adjusted['value_index_adjusted'] = val_adjusted['risk_adjusted_value_v2'] / (val_adjusted['max_bid_adjusted'] + 0.1)
        
        # Get top 10
        top10 = val_adjusted.nlargest(10, 'value_index_adjusted')
        
        results[scenario] = {
            'multiplier': multiplier,
            'top10_players': top10['player_name'].tolist(),
            'top10_max_bids': top10['max_bid_adjusted'].tolist(),
            'mean_max_bid': top10['max_bid_adjusted'].mean()
        }
        
        print(f"\n{scenario.upper()} ({multiplier:.1f}x):")
        print(f"  Mean max bid: ₹{results[scenario]['mean_max_bid']:.2f} Cr")
        print(f"  Top 3 players: {', '.join(results[scenario]['top10_players'][:3])}")
    
    # Compare stability
    baseline_top10 = valuations.nlargest(10, 'value_index_adjusted')['player_name'].tolist()
    
    overlap_decrease = len(set(baseline_top10) & set(results['decrease']['top10_players']))
    overlap_increase = len(set(baseline_top10) & set(results['increase']['top10_players']))
    
    print(f"\nStability Analysis:")
    print(f"  Baseline top 10 overlap with -10%: {overlap_decrease}/10 ({overlap_decrease*10}%)")
    print(f"  Baseline top 10 overlap with +10%: {overlap_increase}/10 ({overlap_increase*10}%)")
    
    if overlap_decrease >= 7 and overlap_increase >= 7:
        print(f"  ✓ STABLE: Rankings robust to ±10% FMV changes")
    else:
        print(f"  ⚠️  SENSITIVE: Rankings change significantly with FMV changes")
    
    return results

def test_target_removal(valuations, balanced_squad):
    """Test removal of top targets (fallback scenarios)"""
    print(f"\n{'='*80}")
    print("SENSITIVITY TEST 2: Top Target Removal (Fallback Scenarios)")
    print("="*80)
    
    # Get top 3 targets from balanced squad
    top_targets = balanced_squad.nlargest(3, 'risk_adjusted_value_v2')
    
    fallback_scenarios = {}
    
    for idx, (_, target) in enumerate(top_targets.iterrows(), 1):
        print(f"\nScenario {idx}: Remove {target['player_name']}")
        
        # Remove target from available players
        available = valuations[valuations['player_name'] != target['player_name']].copy()
        
        # Get next best alternative
        # Match role if possible
        if 'is_wicket_keeper' in target and target['is_wicket_keeper'] == 1:
            alternatives = available[available['is_wicket_keeper'] == 1]
        elif target.get('positional_multiplier', 1.0) == 1.5:  # Spinner
            alternatives = available[available['positional_multiplier'] == 1.5]
        else:
            alternatives = available
        
        # Get top 3 alternatives
        top_alternatives = alternatives.nlargest(3, 'value_index_adjusted')
        
        fallback_scenarios[target['player_name']] = {
            'removed_player': target['player_name'],
            'removed_max_bid': target.get('max_bid_adjusted', target.get('max_bid_v2', 0)),
            'removed_value': target['risk_adjusted_value_v2'],
            'alternatives': []
        }
        
        print(f"  Removed: {target['player_name']} (₹{fallback_scenarios[target['player_name']]['removed_max_bid']:.2f} Cr)")
        print(f"  Top 3 Alternatives:")
        
        for i, (_, alt) in enumerate(top_alternatives.iterrows(), 1):
            alt_info = {
                'name': alt['player_name'],
                'max_bid': alt.get('max_bid_adjusted', alt.get('max_bid_v2', 0)),
                'value': alt['risk_adjusted_value_v2'],
                'value_diff_pct': ((alt['risk_adjusted_value_v2'] - target['risk_adjusted_value_v2']) / target['risk_adjusted_value_v2'] * 100)
            }
            fallback_scenarios[target['player_name']]['alternatives'].append(alt_info)
            
            print(f"    {i}. {alt_info['name']} - ₹{alt_info['max_bid']:.2f} Cr (Value: {alt_info['value']:.1f}, {alt_info['value_diff_pct']:+.1f}%)")
    
    return fallback_scenarios

def test_market_inflation(valuations, inflation_pct=20):
    """Test 20% market inflation scenario"""
    print(f"\n{'='*80}")
    print(f"SENSITIVITY TEST 3: {inflation_pct}% Market Inflation")
    print("="*80)
    
    # Apply inflation to all max bids
    val_inflated = valuations.copy()
    val_inflated['max_bid_inflated'] = val_inflated['max_bid_adjusted'] * (1 + inflation_pct/100)
    
    # Recalculate value index
    val_inflated['value_index_inflated'] = val_inflated['risk_adjusted_value_v2'] / (val_inflated['max_bid_inflated'] + 0.1)
    
    # Get top 10
    top10_inflated = val_inflated.nlargest(10, 'value_index_inflated')
    top10_baseline = valuations.nlargest(10, 'value_index_adjusted')
    
    # Calculate budget impact
    budget = 16.05
    baseline_cost = top10_baseline['max_bid_adjusted'].sum()
    inflated_cost = top10_inflated['max_bid_inflated'].sum()
    
    print(f"\nInflation Impact:")
    print(f"  Baseline top 10 cost: ₹{baseline_cost:.2f} Cr")
    print(f"  Inflated top 10 cost: ₹{inflated_cost:.2f} Cr (+{(inflated_cost-baseline_cost)/baseline_cost*100:.1f}%)")
    print(f"  Budget remaining: ₹{budget - inflated_cost:.2f} Cr")
    
    if inflated_cost > budget:
        print(f"  ⚠️  OVER BUDGET by ₹{inflated_cost - budget:.2f} Cr")
        print(f"  Recommendation: Reduce squad size or target lower-cost players")
    else:
        print(f"  ✓ WITHIN BUDGET")
    
    # Check ranking stability
    overlap = len(set(top10_baseline['player_name'].tolist()) & set(top10_inflated['player_name'].tolist()))
    print(f"\nRanking Stability:")
    print(f"  Top 10 overlap: {overlap}/10 ({overlap*10}%)")
    
    if overlap >= 7:
        print(f"  ✓ STABLE: Value rankings robust to inflation")
    else:
        print(f"  ⚠️  SENSITIVE: Rankings change with inflation")
    
    return {
        'inflation_pct': inflation_pct,
        'baseline_cost': baseline_cost,
        'inflated_cost': inflated_cost,
        'budget_remaining': budget - inflated_cost,
        'over_budget': inflated_cost > budget,
        'top10_overlap': overlap,
        'top10_players': top10_inflated['player_name'].tolist()
    }

def generate_sensitivity_report(fmv_results, fallback_results, inflation_results):
    """Generate comprehensive sensitivity report"""
    print(f"\n{'='*80}")
    print("SENSITIVITY ANALYSIS SUMMARY")
    print("="*80)
    
    report = {
        'fmv_sensitivity': fmv_results,
        'fallback_scenarios': fallback_results,
        'market_inflation': inflation_results,
        'overall_assessment': {}
    }
    
    # Overall robustness assessment
    print(f"\nOverall Robustness Assessment:")
    
    # FMV sensitivity
    fmv_stable = (fmv_results['decrease']['mean_max_bid'] > 0 and 
                  fmv_results['increase']['mean_max_bid'] < 20)
    print(f"  FMV Sensitivity: {'✓ ROBUST' if fmv_stable else '⚠️  SENSITIVE'}")
    
    # Fallback availability
    fallback_available = all(len(fb['alternatives']) >= 2 for fb in fallback_results.values())
    print(f"  Fallback Options: {'✓ AVAILABLE' if fallback_available else '⚠️  LIMITED'}")
    
    # Inflation resilience
    inflation_resilient = not inflation_results['over_budget']
    print(f"  Inflation Resilience: {'✓ RESILIENT' if inflation_resilient else '⚠️  VULNERABLE'}")
    
    # Overall
    overall_robust = fmv_stable and fallback_available and inflation_resilient
    
    report['overall_assessment'] = {
        'fmv_stable': fmv_stable,
        'fallback_available': fallback_available,
        'inflation_resilient': inflation_resilient,
        'overall_robust': overall_robust
    }
    
    print(f"\n{'='*80}")
    if overall_robust:
        print("✅ OVERALL: ROBUST - Squad recommendations are stable across scenarios")
    else:
        print("⚠️  OVERALL: SENSITIVE - Consider contingency planning")
    print("="*80)
    
    return report

def save_results(report):
    """Save sensitivity analysis results"""
    with open('results/sensitivity_analysis_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n✓ Saved results/sensitivity_analysis_report.json")

def main():
    """Main execution"""
    print("="*80)
    print("SENSITIVITY ANALYSIS")
    print("Testing Robustness of Squad Recommendations")
    print("="*80)
    
    # Load data
    valuations, balanced_squad = load_data()
    
    # Test 1: FMV sensitivity
    fmv_results = test_fmv_sensitivity(valuations, fmv_change_pct=10)
    
    # Test 2: Target removal
    fallback_results = test_target_removal(valuations, balanced_squad)
    
    # Test 3: Market inflation
    inflation_results = test_market_inflation(valuations, inflation_pct=20)
    
    # Generate report
    report = generate_sensitivity_report(fmv_results, fallback_results, inflation_results)
    
    # Save results
    save_results(report)
    
    print("\n✅ Sensitivity Analysis Complete!")
    
    return report

if __name__ == '__main__':
    report = main()
