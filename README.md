# tejasadamkondwar-square-one
Square One Solution [IITG.ai Club Recruitment Solution] 
# IITG.ai Square One — Freshers Recruitment Task

- **Name:** Tejas Arun Damkondwar
- **Roll Number:** 260106069
- **GitHub Repository:** `tejasadamkondwar/tejasadamkondwar-square-one`

## Overview
This repository contains my solutions for the **IITG.ai Square One** recruitment challenge:
- **Task 1:** Chess Player Rating (Elo) Prediction (Kaggle regression challenge, evaluated by **MAE**)
- **Task 2 (Bonus):** Offline Chess Bot Tournament (`bot.py` implementing `get_move(fen: str) -> str`)

## Repository Structure
```text
.
├── task1/
│   ├── solution.ipynb       # Complete EDA, cleaning, feature engineering, CV & training
│   ├── submission.csv       # Final 14,732 predictions (id, elo)
│   └── requirements.txt     # Python packages used for Task 1
├── task2/
│   ├── bot.py               # Chess bot implementing get_move(fen: str) -> str
│   └── requirements.txt     # Approved sandbox packages only
└── README.md                # Combined overview for Task 1 & Task 2
