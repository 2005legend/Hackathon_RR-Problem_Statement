"""
Setup Verification Script
Checks if all dependencies are installed and GPU is available
"""

import sys

def check_imports():
    """Check if all required packages are installed"""
    print("=" * 60)
    print("CHECKING PACKAGE INSTALLATIONS")
    print("=" * 60)
    
    packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'xgboost': 'xgboost',
        'pulp': 'pulp',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'reportlab': 'reportlab',
        'openpyxl': 'openpyxl',
        'PyPDF2': 'PyPDF2',
        'yaml': 'pyyaml',
        'joblib': 'joblib',
    }
    
    missing = []
    for module, package in packages.items():
        try:
            __import__(module)
            print(f"✓ {package:20s} - Installed")
        except ImportError:
            print(f"✗ {package:20s} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    else:
        print("\n✅ All packages installed!")
        return True

def check_gpu():
    """Check if GPU is available for XGBoost"""
    print("\n" + "=" * 60)
    print("CHECKING GPU AVAILABILITY")
    print("=" * 60)
    
    try:
        import xgboost as xgb
        
        # Try to get GPU config
        try:
            # Create a small test dataset
            import numpy as np
            from sklearn.datasets import make_regression
            X, y = make_regression(n_samples=100, n_features=10, random_state=42)
            
            # Try to train with GPU
            model = xgb.XGBRegressor(tree_method='gpu_hist', n_estimators=10)
            model.fit(X, y)
            
            print("✅ GPU is available and working!")
            print(f"   XGBoost version: {xgb.__version__}")
            return True
            
        except Exception as e:
            print(f"⚠️  GPU not available: {str(e)}")
            print("   Falling back to CPU (slower but works)")
            print("   To enable GPU:")
            print("   1. Install CUDA toolkit")
            print("   2. pip install xgboost[gpu]")
            return False
            
    except ImportError:
        print("✗ XGBoost not installed")
        return False

def check_data_files():
    """Check if data files exist"""
    print("\n" + "=" * 60)
    print("CHECKING DATA FILES")
    print("=" * 60)
    
    import os
    
    data_dir = 'RR - Player list and Instructions (1)/Rajasthan Royals - Player List and Instructions/Hackathon_data_pack'
    
    required_files = [
        'players.csv',
        'auction_summary.csv',
        'bid_details.csv',
        'player_match_stats.csv',
        'matches.csv',
        'competitions.csv',
        'player_competition_team_mapping.csv'
    ]
    
    missing = []
    for file in required_files:
        filepath = os.path.join(data_dir, file)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath) / 1024  # KB
            print(f"✓ {file:40s} - {size:>8.1f} KB")
        else:
            print(f"✗ {file:40s} - MISSING")
            missing.append(file)
    
    # Check Excel file
    excel_file = 'RR - Player list and Instructions (1)/Rajasthan Royals - Player List and Instructions/Player List.xlsx'
    if os.path.exists(excel_file):
        size = os.path.getsize(excel_file) / 1024
        print(f"✓ {'Player List.xlsx':40s} - {size:>8.1f} KB")
    else:
        print(f"✗ {'Player List.xlsx':40s} - MISSING")
        missing.append('Player List.xlsx')
    
    # Check PDF file
    pdf_file = 'Instructions (1) (1).pdf'
    if os.path.exists(pdf_file):
        size = os.path.getsize(pdf_file) / 1024
        print(f"✓ {'Instructions.pdf':40s} - {size:>8.1f} KB")
    else:
        print(f"✗ {'Instructions.pdf':40s} - MISSING")
        missing.append('Instructions.pdf')
    
    if missing:
        print(f"\n⚠️  Missing files: {', '.join(missing)}")
        return False
    else:
        print("\n✅ All data files present!")
        return True

def check_directories():
    """Check if required directories exist"""
    print("\n" + "=" * 60)
    print("CHECKING DIRECTORY STRUCTURE")
    print("=" * 60)
    
    import os
    
    required_dirs = [
        'data',
        'notebooks',
        'src',
        'tests',
        'results',
        'reports',
        'models',
        'logs'
    ]
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ - Creating...")
            os.makedirs(dir_name, exist_ok=True)
    
    print("\n✅ Directory structure ready!")
    return True

def main():
    """Run all checks"""
    print("\n" + "=" * 60)
    print("RR IPL 2026 AUCTION STRATEGY - SETUP VERIFICATION")
    print("=" * 60)
    
    checks = {
        'Packages': check_imports(),
        'GPU': check_gpu(),
        'Data Files': check_data_files(),
        'Directories': check_directories()
    }
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    for check_name, status in checks.items():
        status_str = "✅ PASS" if status else "⚠️  WARN"
        print(f"{check_name:20s}: {status_str}")
    
    all_critical_pass = checks['Packages'] and checks['Data Files'] and checks['Directories']
    
    if all_critical_pass:
        print("\n🎉 Setup verification complete! Ready to start analysis.")
        if not checks['GPU']:
            print("   Note: GPU not available, will use CPU (slower)")
        print("\nNext steps:")
        print("1. Review config.yaml")
        print("2. Open Jupyter: jupyter notebook")
        print("3. Start with notebooks/data_integration.ipynb")
        return 0
    else:
        print("\n❌ Setup incomplete. Please fix the issues above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
