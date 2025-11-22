# Quick Start Guide: Data Collection for Model V3

## 🎯 Goal
Improve model accuracy from **Spearman 0.579 → 0.70+** by adding critical player data.

---

## 📋 What I've Created for You

### 1. ✅ `PHASE1_DATA_TEMPLATE.csv`
- **Contains:** Top 100 players by value ranking
- **Columns:** All the data fields we need
- **Status:** Ready for you to fill in!

### 2. ✅ `DATA_COLLECTION_REQUEST.md`
- **Contains:** Detailed explanation of each data field
- **Includes:** Sources, examples, priority levels
- **Status:** Reference guide

---

## 🚀 Recommended Approach: Start with Phase 1

### Phase 1: Quick Wins (Highest Impact, Easiest to Collect)

**Focus on these 3 data types for top 100 players:**

#### 1. Captaincy Experience ⭐⭐⭐⭐⭐

**What to collect:**
- `is_captain`: Yes/No (has ever captained any T20 team)
- `t20_matches_as_captain`: Total T20 matches as captain
- `ipl_matches_as_captain`: IPL matches as captain
- `captain_win_rate`: Win % as captain

**Where to find:**
- Go to Cricinfo player profile
- Look for "Captain" stats
- Example: https://www.espncricinfo.com/player/shreyas-iyer-554691

**Time:** ~2-3 minutes per player

---

#### 2. Death Overs Performance (Bowlers Only) ⭐⭐⭐⭐

**What to collect:**
- `death_overs_economy`: Economy in overs 16-20
- `death_overs_wickets`: Wickets in overs 16-20
- `death_overs_dot_pct`: Dot ball % in overs 16-20

**Where to find:**
- Cricinfo player profile → "Bowling by phase"
- IPL Stats → Phase-wise statistics
- Example: https://www.iplt20.com/stats/

**Time:** ~3-4 minutes per bowler

---

#### 3. Powerplay Performance ⭐⭐⭐⭐

**What to collect:**
- `powerplay_sr_batting`: Strike rate in overs 1-6 (batters)
- `powerplay_economy_bowling`: Economy in overs 1-6 (bowlers)
- `powerplay_wickets`: Wickets in overs 1-6 (bowlers)

**Where to find:**
- Cricinfo player profile → "Batting/Bowling by phase"
- IPL Stats → Phase-wise statistics

**Time:** ~3-4 minutes per player

---

## 📝 How to Fill the Template

### Step 1: Open `PHASE1_DATA_TEMPLATE.csv`

You'll see columns like this:

```
player_name,player_id,is_captain,t20_matches_as_captain,...
Saurabh Dubey,123,,,,,,,,,,,,,,,,
Suryansh Shedge,456,,,,,,,,,,,,,,,,
...
```

### Step 2: Fill in Data Row by Row

**Example for Shreyas Iyer:**

```
player_name,player_id,is_captain,t20_matches_as_captain,ipl_matches_as_captain,captain_win_rate,...
Shreyas Iyer,123,Yes,45,23,58.5,,,145.2,,2.5,1.2,5,0,0,100
```

**Tips:**
- Leave blank if data not available
- Use "Yes"/"No" for is_captain
- Use numbers without % sign for percentages (58.5, not 58.5%)
- Use millions for followers (2.5, not 2500000)

### Step 3: Save and Send Back

Once you've filled in as much as you can, save the CSV and I'll:
1. Validate the data
2. Integrate into Model V3
3. Retrain and show you the improvement!

---

## 🎯 Priority Players (Focus Here First)

If you're short on time, focus on these **TOP 20 PLAYERS** first:

1. Saurabh Dubey
2. Suryansh Shedge
3. Sukhdeep Singh Bajwa
4. Ghulam Murtaza
5. Swapnil Singh
6. Mohammed Sharim
7. Sunny Kashyap
8. Yashovardhan Mithilesh Parantap
9. Praveen Dubey
10. Terrance Hinds
11. M Venkatesh
12. Gareth Delany
13. Shiva Singh
14. Adithya Baiju
15. Aman B Bhadoriya
16. Manoj Bhandage
17. Mark Deyal
18. Saurabh Kumar
19. Aryaman Singh
20. Ramakrishna Ghosh

These are the highest-value players where data will have the most impact!

---

## 📊 Data Sources (Quick Links)

### For Captaincy:
- **Cricinfo:** https://www.espncricinfo.com/
  - Search player name
  - Go to "Stats" tab
  - Look for "Captain" section

### For Death/Powerplay Stats:
- **IPL Stats:** https://www.iplt20.com/stats/
  - Filter by phase (Powerplay/Death)
  - Filter by player
  
- **Cricinfo:** https://www.espncricinfo.com/
  - Player profile → "Batting/Bowling by phase"

### For Social Media (Phase 2):
- **Instagram:** https://www.instagram.com/
  - Search player name
  - Check follower count

- **Twitter/X:** https://twitter.com/
  - Search player name
  - Check follower count

---

## ⏱️ Time Estimates

| Task | Players | Time per Player | Total Time |
|------|---------|-----------------|------------|
| **Top 20 only** | 20 | 5-7 min | **2-3 hours** |
| **Top 50** | 50 | 5-7 min | **4-6 hours** |
| **Top 100** | 100 | 5-7 min | **8-12 hours** |

**Recommendation:** Start with top 20, see the improvement, then decide if you want to continue!

---

## 🚀 What Happens Next

### Once You Send Me the Data:

**Day 1:**
1. I'll validate the data
2. Create `feature_engineering_v3.py`
3. Integrate new features

**Day 2:**
1. Retrain models (`valuation_v3.py`)
2. Run validation
3. Show you the improvement!

**Day 3:**
1. Re-optimize squad with better predictions
2. Generate final auction strategy
3. Create comprehensive report

---

## 💡 Tips for Efficient Collection

### 1. Use Multiple Tabs
- Open Cricinfo in one tab
- Open IPL Stats in another
- Open the CSV in Excel/Google Sheets

### 2. Focus on High-Value Players First
- Top 20 players will give you 70% of the benefit
- Don't worry about completing all 100 initially

### 3. Skip What You Can't Find
- If data isn't available, leave it blank
- Model will handle missing data

### 4. Batch by Data Type
- Collect all captaincy data first
- Then all death overs data
- Then all powerplay data
- More efficient than doing one player at a time

---

## ❓ Questions?

**If you're stuck or need help:**

1. **Can't find a player on Cricinfo?**
   - Try alternate spellings
   - Try searching by team name
   - Skip and move to next player

2. **Data not available for a player?**
   - Leave blank, that's fine!
   - Model handles missing data

3. **Not sure about a data field?**
   - Check `DATA_COLLECTION_REQUEST.md` for examples
   - When in doubt, leave blank

---

## 🎯 Expected Results

### Current Model (V2):
- Spearman: 0.579
- R²: 0.424
- MAE: ₹2.31 Cr

### With Phase 1 Data (V3):
- **Expected Spearman: 0.62-0.65** (+7-12%)
- **Expected R²: 0.48-0.52** (+10-15%)
- **Expected MAE: ₹2.0-2.2 Cr** (-5-10%)

### With Phase 1 + Phase 2 Data (V4):
- **Expected Spearman: 0.68-0.72** (+17-24%)
- **Expected R²: 0.55-0.60** (+30-40%)
- **Expected MAE: ₹1.8-2.0 Cr** (-15-20%)

**This would be EXCELLENT for auction prediction!** 🎯

---

## 📁 Files You Have

1. ✅ `PHASE1_DATA_TEMPLATE.csv` - Fill this in!
2. ✅ `DATA_COLLECTION_REQUEST.md` - Reference guide
3. ✅ `QUICK_START_GUIDE.md` - This file

---

## 🎉 Ready to Start?

**Just:**
1. Open `PHASE1_DATA_TEMPLATE.csv`
2. Start with top 20 players
3. Fill in what you can find
4. Send it back when ready!

**I'll take care of the rest!** 🚀

---

**Thank you for helping improve the model! This will make a huge difference!** 🙏
