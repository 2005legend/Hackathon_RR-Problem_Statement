"""
Data Integration Module
Load, clean, merge, and validate all input data sources
"""

import pandas as pd
import numpy as np
import yaml
import json
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration from config.yaml"""
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_csv_files(data_dir):
    """Load all CSV files"""
    print("Loading CSV files...")
    
    players_df = pd.read_csv(f"{data_dir}/players.csv")
    print(f"✓ players.csv: {len(players_df)} rows")
    
    auction_summary_df = pd.read_csv(f"{data_dir}/auction_summary.csv")
    print(f"✓ auction_summary.csv: {len(auction_summary_df)} rows")
    
    bid_details_df = pd.read_csv(f"{data_dir}/bid_details.csv")
    print(f"✓ bid_details.csv: {len(bid_details_df)} rows")
    
    player_match_stats_df = pd.read_csv(f"{data_dir}/player_match_stats.csv")
    print(f"✓ player_match_stats.csv: {len(player_match_stats_df)} rows")
    
    matches_df = pd.read_csv(f"{data_dir}/matches.csv")
    print(f"✓ matches.csv: {len(matches_df)} rows")
    
    competitions_df = pd.read_csv(f"{data_dir}/competitions.csv")
    print(f"✓ competitions.csv: {len(competitions_df)} rows")
    
    player_comp_team_df = pd.read_csv(f"{data_dir}/player_competition_team_mapping.csv")
    print(f"✓ player_competition_team_mapping.csv: {len(player_comp_team_df)} rows")
    
    return {
        'players': players_df,
        'auction_summary': auction_summary_df,
        'bid_details': bid_details_df,
        'player_match_stats': player_match_stats_df,
        'matches': matches_df,
        'competitions': competitions_df,
        'player_comp_team': player_comp_team_df
    }

def load_excel_file(excel_path):
    """Load Player List Excel file"""
    player_list_df = pd.read_excel(excel_path)
    print(f"✓ Player List Excel: {len(player_list_df)} players")
    print(f"  - Indian players: {len(player_list_df[player_list_df['Category']=='Indian'])}")
    print(f"  - Overseas players: {len(player_list_df[player_list_df['Category']=='Overseas'])}")
    return player_list_df

def clean_player_match_stats(df):
    """Clean player match stats - fill missing values"""
    print("Cleaning player_match_stats...")
    
    # Fill batting stats with 0 for bowlers who didn't bat
    batting_cols = ['runs_scored', 'balls_faced', 'strike_rate', 'no_of_sixes', 'no_of_fours']
    for col in batting_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Fill bowling stats with 0 for batters who didn't bowl
    bowling_cols = ['overs_bowled', 'runs_conceded', 'wicket_taken', 'maiden_overs_bowled', 'dot_balls_bowled', 'economy_rate']
    for col in bowling_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Fill fielding stats with 0
    fielding_cols = ['number_of_catches_taken', 'number_of_stumping']
    for col in fielding_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    print(f"✓ Cleaned player_match_stats")
    return df

def normalize_name(name):
    """Normalize player names"""
    if pd.isna(name):
        return name
    return str(name).strip().lower()

def normalize_player_names(datasets, player_list_df):
    """Normalize player names across all datasets"""
    if 'player_name' in datasets['players'].columns:
        datasets['players']['player_name_normalized'] = datasets['players']['player_name'].apply(normalize_name)
    
    if 'player_name' in datasets['player_match_stats'].columns:
        datasets['player_match_stats']['player_name_normalized'] = datasets['player_match_stats']['player_name'].apply(normalize_name)
    
    if 'name' in datasets['auction_summary'].columns:
        datasets['auction_summary']['player_name_normalized'] = datasets['auction_summary']['name'].apply(normalize_name)
    
    if 'player_name' in datasets['bid_details'].columns:
        datasets['bid_details']['player_name_normalized'] = datasets['bid_details']['player_name'].apply(normalize_name)
    
    if 'Player Name' in player_list_df.columns:
        player_list_df['player_name_normalized'] = player_list_df['Player Name'].apply(normalize_name)
    
    print("✓ Player names normalized")
    return datasets, player_list_df

def aggregate_player_stats(player_match_stats_df):
    """Aggregate player match statistics"""
    print("Aggregating player match statistics...")
    
    # Batting aggregations
    batting_agg = player_match_stats_df.groupby('player_id').agg({
        'runs_scored': 'sum',
        'balls_faced': 'sum',
        'no_of_sixes': 'sum',
        'no_of_fours': 'sum',
        'match_id': 'count'
    }).rename(columns={'match_id': 'matches_played'})
    
    # Calculate strike rate
    batting_agg['career_strike_rate'] = (batting_agg['runs_scored'] / batting_agg['balls_faced'] * 100).fillna(0)
    batting_agg['career_batting_avg'] = (batting_agg['runs_scored'] / batting_agg['matches_played']).fillna(0)
    batting_agg['boundary_pct'] = ((batting_agg['no_of_sixes']*6 + batting_agg['no_of_fours']*4) / batting_agg['runs_scored'] * 100).fillna(0)
    
    # Bowling aggregations
    bowling_agg = player_match_stats_df.groupby('player_id').agg({
        'overs_bowled': 'sum',
        'runs_conceded': 'sum',
        'wicket_taken': 'sum',
        'dot_balls_bowled': 'sum',
        'maiden_overs_bowled': 'sum'
    })
    
    # Calculate bowling metrics
    bowling_agg['career_economy'] = (bowling_agg['runs_conceded'] / bowling_agg['overs_bowled']).fillna(0)
    bowling_agg['career_wickets_per_match'] = (bowling_agg['wicket_taken'] / batting_agg['matches_played']).fillna(0)
    bowling_agg['career_dot_ball_pct'] = (bowling_agg['dot_balls_bowled'] / (bowling_agg['overs_bowled'] * 6) * 100).fillna(0)
    
    # Fielding aggregations
    fielding_agg = player_match_stats_df.groupby('player_id').agg({
        'number_of_catches_taken': 'sum',
        'number_of_stumping': 'sum'
    })
    
    fielding_agg['catches_per_match'] = (fielding_agg['number_of_catches_taken'] / batting_agg['matches_played']).fillna(0)
    
    print(f"✓ Aggregated stats for {len(batting_agg)} players")
    
    return batting_agg, bowling_agg, fielding_agg

def create_master_dataset(players_df, batting_agg, bowling_agg, fielding_agg, player_list_df):
    """Create master dataset by merging all data"""
    print("Creating master dataset...")
    
    # Start with players dataset
    master_df = players_df.copy()
    
    # Merge batting stats
    master_df = master_df.merge(batting_agg, left_on='player_id', right_index=True, how='left')
    print(f"✓ Merged batting stats: {master_df.shape}")
    
    # Merge bowling stats
    master_df = master_df.merge(bowling_agg, left_on='player_id', right_index=True, how='left')
    print(f"✓ Merged bowling stats: {master_df.shape}")
    
    # Merge fielding stats
    master_df = master_df.merge(fielding_agg, left_on='player_id', right_index=True, how='left')
    print(f"✓ Merged fielding stats: {master_df.shape}")
    
    # Merge with player list (base prices)
    master_df = master_df.merge(
        player_list_df[['player_name_normalized', 'Base Price', 'Category']],
        on='player_name_normalized',
        how='left'
    )
    print(f"✓ Merged player list: {master_df.shape}")
    
    # Fill missing values with 0 for stats
    stat_columns = master_df.select_dtypes(include=[np.number]).columns
    master_df[stat_columns] = master_df[stat_columns].fillna(0)
    
    print(f"\n✅ Master dataset created: {master_df.shape}")
    return master_df

def calculate_column_completeness(df):
    """Calculate completeness percentage for each column"""
    completeness = {}
    for col in df.columns:
        non_null_count = df[col].notna().sum()
        total_count = len(df)
        completeness[col] = {
            'non_null_count': int(non_null_count),
            'total_count': int(total_count),
            'completeness_pct': float((non_null_count / total_count) * 100) if total_count > 0 else 0.0
        }
    return completeness

def identify_outliers(df, threshold=3):
    """Identify outliers using z-score method (>3 std dev)"""
    outliers = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        # Skip columns with all zeros or no variance
        if df[col].std() == 0 or df[col].sum() == 0:
            continue
        
        # Calculate z-scores
        mean = df[col].mean()
        std = df[col].std()
        z_scores = np.abs((df[col] - mean) / std)
        
        # Find outliers
        outlier_mask = z_scores > threshold
        outlier_count = outlier_mask.sum()
        
        if outlier_count > 0:
            outlier_values = df.loc[outlier_mask, col].tolist()
            outliers[col] = {
                'count': int(outlier_count),
                'percentage': float((outlier_count / len(df)) * 100),
                'mean': float(mean),
                'std': float(std),
                'threshold': float(threshold),
                'sample_values': [float(v) for v in outlier_values[:5]]  # First 5 outliers
            }
    
    return outliers

def validate_data_integrity(master_df):
    """Validate data integrity and flag issues"""
    validation_issues = []
    
    # Check for duplicate player_ids
    duplicate_ids = master_df['player_id'].duplicated().sum()
    if duplicate_ids > 0:
        validation_issues.append({
            'type': 'duplicate_player_ids',
            'count': int(duplicate_ids),
            'severity': 'high'
        })
    
    # Check for players without names
    missing_names = master_df['player_name'].isna().sum()
    if missing_names > 0:
        validation_issues.append({
            'type': 'missing_player_names',
            'count': int(missing_names),
            'severity': 'high'
        })
    
    # Check for negative values in counting stats
    counting_stats = ['runs_scored', 'balls_faced', 'wicket_taken', 'overs_bowled', 'matches_played']
    for col in counting_stats:
        if col in master_df.columns:
            negative_count = (master_df[col] < 0).sum()
            if negative_count > 0:
                validation_issues.append({
                    'type': f'negative_values_in_{col}',
                    'count': int(negative_count),
                    'severity': 'medium'
                })
    
    # Check for unrealistic strike rates (>300)
    if 'career_strike_rate' in master_df.columns:
        unrealistic_sr = (master_df['career_strike_rate'] > 300).sum()
        if unrealistic_sr > 0:
            validation_issues.append({
                'type': 'unrealistic_strike_rate',
                'count': int(unrealistic_sr),
                'severity': 'low',
                'note': 'Strike rate > 300'
            })
    
    # Check for unrealistic economy rates (>20)
    if 'career_economy' in master_df.columns:
        unrealistic_econ = (master_df['career_economy'] > 20).sum()
        if unrealistic_econ > 0:
            validation_issues.append({
                'type': 'unrealistic_economy_rate',
                'count': int(unrealistic_econ),
                'severity': 'low',
                'note': 'Economy rate > 20'
            })
    
    return validation_issues

def generate_quality_report(datasets, master_df):
    """Generate comprehensive data quality report"""
    print("\nGenerating data quality report...")
    
    quality_report = {
        'timestamp': pd.Timestamp.now().isoformat(),
        'datasets': {},
        'master_dataset': {},
        'column_completeness': {},
        'outliers': {},
        'validation_issues': []
    }
    
    # Report for each dataset
    for name, df in datasets.items():
        quality_report['datasets'][name] = {
            'rows': len(df),
            'columns': len(df.columns),
            'missing_values': int(df.isnull().sum().sum()),
            'completeness_pct': float((1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100)
        }
    
    # Report for master dataset
    quality_report['master_dataset'] = {
        'rows': len(master_df),
        'columns': len(master_df.columns),
        'missing_values': int(master_df.isnull().sum().sum()),
        'completeness_pct': float((1 - master_df.isnull().sum().sum() / (master_df.shape[0] * master_df.shape[1])) * 100),
        'players_with_stats': int((master_df['matches_played'] > 0).sum()),
        'players_with_base_price': int(master_df['Base Price'].notna().sum())
    }
    
    # Calculate column-level completeness
    print("  - Calculating column completeness...")
    quality_report['column_completeness'] = calculate_column_completeness(master_df)
    
    # Identify outliers
    print("  - Identifying outliers (>3 std dev)...")
    quality_report['outliers'] = identify_outliers(master_df, threshold=3)
    
    # Validate data integrity
    print("  - Validating data integrity...")
    quality_report['validation_issues'] = validate_data_integrity(master_df)
    
    # Summary statistics
    quality_report['summary'] = {
        'total_columns': len(master_df.columns),
        'columns_with_outliers': len(quality_report['outliers']),
        'total_validation_issues': len(quality_report['validation_issues']),
        'high_severity_issues': sum(1 for issue in quality_report['validation_issues'] if issue['severity'] == 'high'),
        'medium_severity_issues': sum(1 for issue in quality_report['validation_issues'] if issue['severity'] == 'medium'),
        'low_severity_issues': sum(1 for issue in quality_report['validation_issues'] if issue['severity'] == 'low')
    }
    
    print("✓ Quality report generated")
    return quality_report

def save_outputs(master_df, datasets, quality_report, output_dir):
    """Save all outputs"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save master dataset
    master_df.to_csv(f"{output_dir}/master_dataset.csv", index=False)
    print(f"✓ Saved master_dataset.csv ({len(master_df)} rows)")
    
    # Save data quality report
    with open(f"{output_dir}/data_quality_report.json", 'w') as f:
        json.dump(quality_report, f, indent=2)
    print(f"✓ Saved data_quality_report.json")
    
    # Save individual cleaned datasets
    datasets['auction_summary'].to_csv(f"{output_dir}/auction_summary_clean.csv", index=False)
    datasets['bid_details'].to_csv(f"{output_dir}/bid_details_clean.csv", index=False)
    datasets['player_match_stats'].to_csv(f"{output_dir}/player_match_stats_clean.csv", index=False)
    datasets['matches'].to_csv(f"{output_dir}/matches_clean.csv", index=False)
    print(f"✓ Saved cleaned datasets")

def main():
    """Main execution function"""
    print("=" * 60)
    print("DATA INTEGRATION MODULE")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    data_dir = config['data_paths']['raw_data_dir']
    player_list_excel = config['data_paths']['player_list_excel']
    output_dir = config['data_paths']['output_dir']
    
    # Load all data
    datasets = load_csv_files(data_dir)
    player_list_df = load_excel_file(player_list_excel)
    
    # Clean data
    datasets['player_match_stats'] = clean_player_match_stats(datasets['player_match_stats'])
    
    # Normalize names
    datasets, player_list_df = normalize_player_names(datasets, player_list_df)
    
    # Aggregate stats
    batting_agg, bowling_agg, fielding_agg = aggregate_player_stats(datasets['player_match_stats'])
    
    # Create master dataset
    master_df = create_master_dataset(
        datasets['players'],
        batting_agg,
        bowling_agg,
        fielding_agg,
        player_list_df
    )
    
    # Generate quality report
    quality_report = generate_quality_report(datasets, master_df)
    
    print("\n" + "=" * 60)
    print("DATA QUALITY REPORT SUMMARY")
    print("=" * 60)
    print(f"Master Dataset Completeness: {quality_report['master_dataset']['completeness_pct']:.2f}%")
    print(f"Total Columns: {quality_report['summary']['total_columns']}")
    print(f"Columns with Outliers: {quality_report['summary']['columns_with_outliers']}")
    print(f"Validation Issues: {quality_report['summary']['total_validation_issues']}")
    print(f"  - High Severity: {quality_report['summary']['high_severity_issues']}")
    print(f"  - Medium Severity: {quality_report['summary']['medium_severity_issues']}")
    print(f"  - Low Severity: {quality_report['summary']['low_severity_issues']}")
    
    # Display outlier columns
    if quality_report['outliers']:
        print(f"\nColumns with Outliers (>3 std dev):")
        for col, info in list(quality_report['outliers'].items())[:10]:  # Show first 10
            print(f"  - {col}: {info['count']} outliers ({info['percentage']:.2f}%)")
    
    # Display validation issues
    if quality_report['validation_issues']:
        print(f"\nValidation Issues:")
        for issue in quality_report['validation_issues']:
            print(f"  - [{issue['severity'].upper()}] {issue['type']}: {issue['count']} occurrences")
    
    print(f"\n(Full report saved to data_quality_report.json)")
    
    # Save outputs
    save_outputs(master_df, datasets, quality_report, output_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total players: {len(master_df)}")
    print(f"Players with stats: {(master_df['matches_played'] > 0).sum()}")
    print(f"Players with base price: {master_df['Base Price'].notna().sum()}")
    print(f"Wicket-keepers: {master_df['is_wicket_keeper'].sum()}")
    
    print("\n✅ Data Integration Complete!")
    return master_df, datasets, quality_report

if __name__ == '__main__':
    master_df, datasets, quality_report = main()
