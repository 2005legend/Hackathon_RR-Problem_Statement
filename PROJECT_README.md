# Rajasthan Royals IPL 2026 Auction Strategy

## 🏆 Project Overview

Data-driven auction strategy for Rajasthan Royals IPL 2026, developed for the RR Hackathon. This project uses advanced analytics, machine learning, and cricket intelligence to recommend optimal player acquisitions within budget constraints.

## 📊 Final Recommendation

### Option A - Primary Squad (Recommended)

| # | Player Name | Category | Base Price | Max Bid | Role |
|---|-------------|----------|------------|---------|------|
| 1 | Andre Russell | Overseas | Rs 1.0 Cr | **Rs 3.0 Cr** | Power All-Rounder |
| 2 | Ravi Bishnoi | Indian | Rs 1.0 Cr | **Rs 2.5 Cr** | Leg-Spinner |
| 3 | Upendra Yadav | Indian | Rs 0.3 Cr | **Rs 1.5 Cr** | WK-Batsman |
| 4 | Venkatesh Iyer | Indian | Rs 1.0 Cr | **Rs 2.0 Cr** | All-Rounder |
| 5 | Rahul Chahar | Indian | Rs 1.0 Cr | **Rs 1.5 Cr** | Leg-Spinner |
| 6 | Vijay Shankar | Indian | Rs 0.3 Cr | **Rs 1.5 Cr** | All-Rounder |
| 7 | Mahipal Lomror | Indian | Rs 0.3 Cr | **Rs 1.0 Cr** | Finisher |
| 8 | Mohit Sharma | Indian | Rs 0.3 Cr | **Rs 1.0 Cr** | Pace Bowler |
| 9 | Abhinav Manohar | Indian | Rs 0.3 Cr | **Rs 1.0 Cr** | Finisher |

**Total Budget:** Rs 15.0 Cr | **Remaining:** Rs 1.05 Cr | **Players:** 9 (1 Overseas, 8 Indian)

## 🎯 Key Features

### 1. Data-Driven Analysis
- Comprehensive player performance analysis (2022-2024)
- Advanced feature engineering with 50+ cricket-specific metrics
- Machine learning models for player valuation

### 2. Strategic Framework
- **Venue-Specific Strategy:** Optimized for Sawai Mansingh Stadium (spin-friendly)
- **Gap Analysis:** Addresses critical needs (WK, Spinner, Death Bowling)
- **Budget Optimization:** Maximum value within Rs 16.05 Cr constraint

### 3. Multiple Squad Options
- **Option A:** Primary squad (balanced approach)
- **Option B:** Backup squad (if primary targets unavailable)
- **Option C:** Value squad (budget-conscious with Rs 4+ Cr buffer)
- **Option D:** Aggressive squad (go big on stars)

## 📁 Project Structure

```
├── src/                          # Core analysis modules
│   ├── data_integration.py       # Data loading and preprocessing
│   ├── feature_engineering_v2.py # Advanced feature creation
│   ├── valuation_v2.py          # Player valuation models
│   ├── squad_optimization_v2.py  # Squad selection optimization
│   └── cricket_intelligence.py   # Cricket-specific analytics
│
├── results/                      # Analysis outputs
│   ├── RajasthanRoyals_Presentation.pdf  # Final submission
│   ├── RR_VERIFIED_FINAL_SQUADS.xlsx     # Squad options
│   └── FINAL_COMPLETE_SUMMARY.md         # Detailed analysis
│
├── data/                         # Input data (not in repo)
│   ├── cricket_data.csv         # Player statistics
│   └── Player_List.xlsx         # Available players
│
├── config.yaml                   # Configuration
├── constraints.json              # Budget and role constraints
└── README.md                     # This file
```

## 🚀 Quick Start

### Prerequisites
```bash
python 3.11+
pandas, numpy, scikit-learn
openpyxl, reportlab
```

### Installation
```bash
# Clone repository
git clone <repo-url>
cd rr-ipl-2026-auction

# Install dependencies
pip install -r requirements.txt

# Run complete analysis
python run_all.py
```

## 📈 Methodology

### Phase 1: Data Integration
- Loaded 336 available players from official list
- Integrated cricket statistics (2022-2024)
- Validated data quality and completeness

### Phase 2: Feature Engineering
- **Batting Metrics:** Runs, Strike Rate, Boundaries, Consistency
- **Bowling Metrics:** Wickets, Economy, Death Bowling Performance
- **Role Classification:** Death Bowler, Spinner, Finisher, All-Rounder
- **Performance Scores:** Weighted composite metrics

### Phase 3: Player Valuation
- Machine learning models for fair value estimation
- Market intelligence and auction dynamics
- Budget allocation optimization

### Phase 4: Squad Optimization
- Constraint satisfaction (budget, overseas limit, roles)
- Multi-objective optimization (performance + value)
- Scenario planning with 4 squad options

## 🎯 Strategic Rationale

### Why This Squad Wins IPL 2026

**1. Death Overs Mastery**
- Russell/Pathirana + Archer = Elite death attack
- Lomror + Manohar = Explosive finishing

**2. Spin Dominance at Home**
- Bishnoi + Chahar + Jadeja = 3 quality spinners
- Perfect for Jaipur's spin-friendly conditions

**3. All-Rounder Depth**
- Russell, Iyer, Shankar, Lomror = 4 all-rounders
- Flexibility to adapt to any match situation

**4. Gap Filling**
- ✅ Backup WK: Upendra Yadav
- ✅ Indian Spinners: Bishnoi + Chahar
- ✅ Death Bowling: Russell
- ✅ Middle-Order: Iyer + Shankar
- ✅ Finishers: Russell + Lomror + Manohar

## 📊 Key Insights

### Critical Gaps Addressed
- **Before:** Only 1 WK (Jurel), 1 Spinner (Jadeja), Thin death bowling
- **After:** Backup WK, 3 Spinners, Elite death bowling, Deep batting

### Budget Efficiency
- **Total Spend:** Rs 15.0 Cr (93.5% of budget)
- **Value Picks:** Lomror (SR 157.5), Mohit Sharma (121W) at Rs 1 Cr each
- **Premium Acquisitions:** Russell (Rs 3 Cr), Bishnoi (Rs 2.5 Cr)

### Risk Mitigation
- 4 squad options for auction flexibility
- Backup targets for each critical role
- Budget buffer for opportunistic buys

## 📄 Deliverables

1. **Presentation PDF** (`results/RajasthanRoyals_Presentation.pdf`)
   - Complete strategy document
   - All 4 squad options with detailed analysis
   - Auction execution strategy
   - Risk mitigation plans

2. **Squad Excel** (`results/RR_VERIFIED_FINAL_SQUADS.xlsx`)
   - Option A: Primary Squad
   - Option B: Backup Squad
   - All players verified in official list

3. **Analysis Reports** (`results/`)
   - Detailed performance analysis
   - Valuation reports
   - Optimization results

## 🏅 Competition Details

- **Event:** Rajasthan Royals IPL 2026 Hackathon
- **Deadline:** November 22, 2025, 11:59 PM
- **Submission:** Squad selection + Strategy PDF
- **Constraints:** 
  - Budget: Rs 16.05 Cr
  - Players: 2-9 from official list
  - Overseas: Maximum 1
  - Critical Roles: WK, Spinner, Death Bowler

## 👥 Team

Developed with data-driven insights and cricket intelligence for Rajasthan Royals.

## 📝 License

This project was created for the RR IPL 2026 Hackathon.

---

**Status:** ✅ Submitted | **Date:** November 22, 2025

**Championship Formula:** Elite Death Bowling + Spin Depth + Finishing Power + All-Rounder Flexibility = IPL 2026 Trophy 🏆
