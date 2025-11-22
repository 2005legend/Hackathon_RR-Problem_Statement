"""
Run All Modules - Complete Pipeline
Executes the entire RR IPL 2026 Auction Strategy pipeline
"""

import sys
import os

def run_module(module_name, script_path):
    """Run a module and check for errors"""
    print("\n" + "=" * 70)
    print(f"RUNNING: {module_name}")
    print("=" * 70)
    
    result = os.system(f"python {script_path}")
    
    if result != 0:
        print(f"\n❌ ERROR in {module_name}")
        return False
    
    print(f"\n✅ {module_name} completed successfully")
    return True

def main():
    """Run all modules in sequence"""
    print("=" * 70)
    print("RR IPL 2026 AUCTION STRATEGY - COMPLETE PIPELINE")
    print("=" * 70)
    
    modules = [
        ("Data Integration", "src/data_integration.py"),
        ("Feature Engineering", "src/feature_engineering.py"),
        ("Cricket Intelligence", "src/cricket_intelligence.py"),
        ("Valuation", "src/valuation.py"),
        ("Optimization", "src/optimization.py"),
    ]
    
    for module_name, script_path in modules:
        success = run_module(module_name, script_path)
        if not success:
            print(f"\n❌ Pipeline failed at: {module_name}")
            sys.exit(1)
    
    print("\n" + "=" * 70)
    print("✅ PIPELINE COMPLETE!")
    print("=" * 70)
    print("\nOutputs saved in results/ directory:")
    print("  - master_dataset.csv")
    print("  - features_dataset.csv")
    print("  - features_with_boosts.csv")
    print("  - features_with_valuations.csv")
    print("  - value_rankings.csv")
    print("  - optimized_squad.csv")
    print("  - optimized_squad.json")
    print("  - player_scorecards.json")
    print("\nNext steps:")
    print("  1. Review optimized_squad.csv for final player selection")
    print("  2. Check player_scorecards.json for detailed player analysis")
    print("  3. Review value_rankings.csv for alternative options")

if __name__ == '__main__':
    main()
