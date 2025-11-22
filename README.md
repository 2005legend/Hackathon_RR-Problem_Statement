# Rajasthan Royals - IPL 2026 Auction Strategy

## 🏆 Project Overview

Data-driven auction strategy for Rajasthan Royals IPL 2026, developed for the RR Hackathon. This project uses machine learning, statistical analysis, and cricket intelligence to recommend optimal player acquisitions within budget constraints.

## 📊 Final Squad Recommendation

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

- **Multi-Option Strategy:** 4 flexible squad options for auction adaptability
- **Data-Driven Analysis:** ML-based player valuation and performance prediction
- **Budget Optimization:** Constraint-based optimization within Rs 16.05 Cr purse
- **Gap Analysis:** Addresses critical needs (WK, Spinner, Death Bowler, Finisher)
- **Venue-Specific:** Optimized for Jaipur's spin-friendly conditions

## 📁 Project Structure

```
├── src/                          # Core Python modules
│   ├── data_integration.py       # Data loading and preprocessing
│   ├── feature_engineering_v2.py # Feature creation and engineering
│   ├── valuation_v2.py          # Player valuation models
│   ├── squad_optimization_v2.py  # Squad selection optimization
│   ├── cricket_intelligence.py   # Cricket-specific analytics
│   └── market_intelligence.py    # Auction market analysis
├── results/                      # Analysis outputs and reports
│   ├── RajasthanRoyals_Presentation.pdf  # Final submission
│   ├── RR_VERIFIED_FINAL_SQUADS.xlsx     # Squad options
│   └── *.md                      # Analysis reports
├── notebooks/                    # Jupyter notebooks for exploration
├── config.yaml                   # Configuration parameters
├── constraints.json              # Budget and role constraints
└── requirements.txt              # Python dependencies
```

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
pip install -r requirements.txt
```

### Run Complete Analysis
```bash
python run_all.py
```

### Generate Final Squad
```bash
python create_100percent_verified_squads.py
```

## 📈 Methodology

### 1. Data Integration
- Player statistics (2022-2024 IPL seasons)
- Performance metrics (batting, bowling, fielding)
- Market intelligence (base prices, categories)

### 2. Feature Engineering
- Performance scores (runs, wickets, strike rates)
- Role-specific metrics (death bowling, finishing ability)
- Consistency and form indicators

### 3. Player Valuation
- Statistical modeling of player value
- Role-based importance weighting
- Budget-adjusted recommendations

### 4. Squad Optimization
- Constraint satisfaction (budget, overseas limit, roles)
- Multi-objective optimization (performance + value)
- Scenario planning (4 squad options)

## 🎯 Strategic Rationale

### Critical Gaps Addressed
1. **Backup Wicket-keeper:** Upendra Yadav provides depth behind Dhruv Jurel
2. **Indian Spinner:** Ravi Bishnoi + Rahul Chahar (2 leg-spinners for Jaipur)
3. **Death Bowling:** Andre Russell complements injury-prone Jofra Archer
4. **Middle-Order Depth:** Venkatesh Iyer, Vijay Shankar add stability
5. **Finishing Power:** Russell, Lomror, Manohar provide explosive lower-order

### Why This Squad Wins IPL 2026
- **Death Overs Mastery:** Russell + Archer = elite death combination
- **Spin Dominance:** 3 quality spinners (Bishnoi, Chahar, Jadeja) for home advantage
- **All-Rounder Depth:** 4 all-rounders provide tactical flexibility
- **Finishing Power:** Multiple explosive hitters in lower order
- **Budget Efficiency:** Rs 1.05 Cr buffer for opportunistic buys

## 📊 Key Results

- **Total Players:** 9 (within 2-9 constraint)
- **Budget Utilization:** 93.5% (Rs 15.0 Cr / Rs 16.05 Cr)
- **Overseas Players:** 1 (within limit)
- **Indian Players:** 8
- **Critical Roles Filled:** ✅ WK, ✅ Spinner, ✅ Death Bowler, ✅ Finisher

## 📄 Deliverables

1. **Presentation PDF:** Comprehensive strategy document with all 4 squad options
2. **Excel Workbook:** Detailed squad breakdowns with player stats
3. **Analysis Reports:** Performance metrics, gap analysis, risk mitigation
4. **Source Code:** Reproducible Python pipeline

## 🔧 Technologies Used

- **Python 3.11**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning
- **ReportLab** - PDF generation
- **OpenPyXL** - Excel file handling

## 👥 Team

Developed for Rajasthan Royals IPL 2026 Hackathon

## 📅 Timeline

- **Submission Deadline:** November 22, 2025, 11:59 PM
- **Status:** ✅ Complete and Submitted

## 📝 License

This project was developed for the Rajasthan Royals IPL 2026 Hackathon.

---

**Note:** All player data sourced from official IPL statistics (2022-2024 seasons). Squad recommendations based on data-driven analysis and strategic assessment of team needs.
