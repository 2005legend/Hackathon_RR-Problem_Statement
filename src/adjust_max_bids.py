"""
Adjust max bids for emerging talent and critical roles
Apply market intelligence and RR-specific premiums
"""

import pandas as pd
import numpy as np

print("=" * 80)
print("ADJUSTING MAX BIDS FOR AUCTION REALITY")
print("=" * 80)

# Load valuations
valuations = pd.read_csv('results/value_rankings_v2.csv')
features = pd.read_csv('results/features_v2.csv')

# Merge
vf = valuations.merge(
    features[['player_id', 'total_matches', 'recent_matches']],
    on='player_id',
    how='left'
)

# Create adjusted max bids
vf['max_bid_original'] = vf['max_bid_v2'].copy()
vf['max_bid_adjusted'] = vf['max_bid_v2'].copy()
vf['adjustment_reason'] = ''

print("\nApplying adjustments...")

# Adjustment 1: Emerging Talent Premium (limited auction history, high performance)
emerging_mask = (
    (vf['total_matches'] < 40) &  # Limited history
    (vf['base_performance_score_v2'] > 65) &  # Strong performance
    (vf['max_bid_v2'] < 2.0)  # Currently undervalued
)

emerging_premium = 1.8  # 80% increase
vf.loc[emerging_mask, 'max_bid_adjusted'] = vf.loc[emerging_mask, 'max_bid_v2'] * emerging_premium
vf.loc[emerging_mask, 'adjustment_reason'] = f'Emerging Talent Premium ({emerging_premium}x)'

print(f"  ✓ Applied Emerging Talent Premium to {emerging_mask.sum()} players")

# Adjustment 2: Spinner Premium (critical for RR + Jaipur)
spinner_mask = (
    (vf['positional_multiplier'] == 1.5) &  # Spinners
    (vf['base_performance_score_v2'] > 60) &  # Decent performance
    (vf['max_bid_adjusted'] < 3.0)  # Not already expensive
)

spinner_premium = 1.5  # Additional 50% for spinners
vf.loc[spinner_mask, 'max_bid_adjusted'] = vf.loc[spinner_mask, 'max_bid_adjusted'] * spinner_premium
vf.loc[spinner_mask, 'adjustment_reason'] += f' + Spinner Premium ({spinner_premium}x)'

print(f"  ✓ Applied Spinner Premium to {spinner_mask.sum()} players")

# Adjustment 3: Keeper Premium (critical shortage)
keeper_mask = (
    (vf['is_wicket_keeper'] == 1) &
    (vf['base_performance_score_v2'] > 60)
)

keeper_premium = 1.3  # Additional 30% for keepers
vf.loc[keeper_mask, 'max_bid_adjusted'] = vf.loc[keeper_mask, 'max_bid_adjusted'] * keeper_premium
vf.loc[keeper_mask, 'adjustment_reason'] += f' + Keeper Premium ({keeper_premium}x)'

print(f"  ✓ Applied Keeper Premium to {keeper_mask.sum()} players")

# Adjustment 4: Floor price (minimum realistic bid)
floor_price = 0.50  # Minimum ₹0.50 Cr for top 200 players
top_200_mask = vf.index < 200
vf.loc[top_200_mask & (vf['max_bid_adjusted'] < floor_price), 'max_bid_adjusted'] = floor_price
vf.loc[top_200_mask & (vf['max_bid_adjusted'] < floor_price), 'adjustment_reason'] += ' + Floor Price'

# Adjustment 5: Cap at reasonable maximum
cap_price = 8.0  # Cap at ₹8 Cr (unless already higher)
vf.loc[vf['max_bid_adjusted'] > cap_price, 'max_bid_adjusted'] = np.minimum(
    vf.loc[vf['max_bid_adjusted'] > cap_price, 'max_bid_adjusted'],
    cap_price
)

# Recalculate value index with adjusted bids
vf['value_index_adjusted'] = vf['risk_adjusted_value_v2'] / (vf['max_bid_adjusted'] + 0.1)

# Save adjusted valuations
vf_save = vf[['player_id', 'player_name', 'is_wicket_keeper', 'base_performance_score_v2',
              'positional_multiplier', 'positional_value_v2', 'fmv_mean_v2', 'fmv_std_v2',
              'max_bid_original', 'max_bid_adjusted', 'adjustment_reason',
              'value_index_v2', 'value_index_adjusted', 'risk_adjusted_value_v2']]

vf_save = vf_save.sort_values('value_index_adjusted', ascending=False)

vf_save.to_csv('results/value_rankings_v2_adjusted.csv', index=False)

print(f"\n✓ Saved adjusted valuations to results/value_rankings_v2_adjusted.csv")

# Show top 20 with adjustments
print("\n" + "=" * 80)
print("TOP 20 PLAYERS - ADJUSTED MAX BIDS")
print("=" * 80)

top20 = vf_save.head(20)

print(f"\n{'#':<4} {'Player':<30} {'Original':<12} {'Adjusted':<12} {'Change':<10} {'Reason':<30}")
print("-" * 100)

for i, (_, p) in enumerate(top20.iterrows(), 1):
    change_pct = ((p['max_bid_adjusted'] - p['max_bid_original']) / p['max_bid_original'] * 100) if p['max_bid_original'] > 0 else 0
    reason = p['adjustment_reason'][:28] if len(p['adjustment_reason']) > 0 else 'No adjustment'
    
    print(f"{i:<4} {p['player_name']:<30} ₹{p['max_bid_original']:>9.2f}Cr ₹{p['max_bid_adjusted']:>9.2f}Cr "
          f"{change_pct:>7.0f}% {reason:<30}")

# Summary statistics
print("\n" + "=" * 80)
print("ADJUSTMENT SUMMARY")
print("=" * 80)

adjusted_count = (vf['max_bid_adjusted'] != vf['max_bid_original']).sum()
avg_increase = ((vf['max_bid_adjusted'] - vf['max_bid_original']) / vf['max_bid_original'] * 100).mean()

print(f"\nPlayers adjusted: {adjusted_count} / {len(vf)}")
print(f"Average increase: {avg_increase:.1f}%")
print(f"\nOriginal max bid range: ₹{vf['max_bid_original'].min():.2f} - ₹{vf['max_bid_original'].max():.2f} Cr")
print(f"Adjusted max bid range: ₹{vf['max_bid_adjusted'].min():.2f} - ₹{vf['max_bid_adjusted'].max():.2f} Cr")

# Show specific players of interest
print("\n" + "=" * 80)
print("TIER 2 PLAYERS - BEFORE & AFTER")
print("=" * 80)

tier2_players = ['Saurabh Dubey', 'Praveen Dubey', 'Michael Leask']

for pname in tier2_players:
    p = vf_save[vf_save['player_name'] == pname]
    if len(p) > 0:
        p = p.iloc[0]
        change = p['max_bid_adjusted'] - p['max_bid_original']
        change_pct = (change / p['max_bid_original'] * 100) if p['max_bid_original'] > 0 else 0
        
        print(f"\n{pname}:")
        print(f"  Original Max Bid: ₹{p['max_bid_original']:.2f} Cr")
        print(f"  Adjusted Max Bid: ₹{p['max_bid_adjusted']:.2f} Cr")
        print(f"  Change:           +₹{change:.2f} Cr (+{change_pct:.0f}%)")
        print(f"  Reason:           {p['adjustment_reason']}")
        print(f"  Performance:      {p['base_performance_score_v2']:.1f}")

print("\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)

print("""
✅ Adjusted max bids now reflect:
  • Emerging talent premium (1.8x for limited history, high performance)
  • Spinner premium (1.5x for critical role + Jaipur advantage)
  • Keeper premium (1.3x for critical shortage)
  • Floor price (₹0.50 Cr minimum for top 200)

These adjusted values are more realistic for IPL 2026 auction dynamics.

Use 'value_rankings_v2_adjusted.csv' for final squad optimization.
""")
