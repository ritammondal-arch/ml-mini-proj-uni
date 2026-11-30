# Grouping mall shoppers with K-Means clustering

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ritammondal-arch/ml-mini-proj-uni/blob/main/project_notebook.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This is our college machine learning mini-project, ready to run in Google Colab (a free browser-based tool from Google that lets anyone run Python code on cloud computers with zero local installation) and present in class.

In plain terms, we used machine learning (teaching computers to spot patterns in real data on their own instead of writing manual if-then rules for every case) to sort 200 shopping mall customers into natural groups based on how much they earn and how much they spend.

## Table of contents
1. [Why we built this](#why-we-built-this)
2. [About the dataset](#about-the-dataset)
3. [How the grouping works](#how-the-grouping-works)
4. [Charts and what we found](#charts-and-what-we-found)
5. [The five customer groups](#the-five-customer-groups)
6. [Slides and viva cheat sheet](#slides-and-viva-cheat-sheet)
7. [Files in this repo](#files-in-this-repo)
8. [How to run it yourself](#how-to-run-it-yourself)
9. [Team members](#team-members)

---

## Why we built this

If a shopping mall sends the exact same discount coupon or luxury ad to every customer on its mailing list, most people ignore it. Budget shoppers skip luxury promos, and big spenders barely notice small coupons.

Our goal was to use unsupervised learning (a branch of machine learning where the computer discovers natural groups in raw data without pre-labeled answers) to split shoppers into clear pockets. We chose K-Means clustering (an algorithm that splits rows into a chosen number of groups by matching each person to the closest center) because its visual plots make the customer types easy to see at a glance.

---

## About the dataset

We used the [Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) shared on Kaggle by Vijay Choudhary (`vjchoudhary7`).

It has 200 rows and 5 columns, with zero null values (empty cells in a spreadsheet table where no number or label was ever saved for that shopper). Because Google Colab asks for a private Kaggle login file to download directly from Kaggle, our notebook pulls a verified raw CSV copy from GitHub first and falls back to `data/Mall_Customers.csv` if you are offline.

| Column | Type | Range or values | What it means |
|---|---|---|---|
| `CustomerID` | Whole number | 1 to 200 | Just a row ID for each shopper (we drop this before grouping) |
| `Gender` | Category | Female (56%), Male (44%) | Customer gender recorded on the membership card |
| `Age` | Whole number | 18 to 70 years | Shopper age (average is 38.85, typical spread is 13.97) |
| `Annual Income (k$)` | Whole number | \$15k to \$137k | Yearly income in thousands of dollars (average is \$60.56k) |
| `Spending Score (1-100)` | Whole number | 1 to 99 | A score given by the mall showing how freely that person buys (average is 50.20) |

---

## How the grouping works

Before building any model, we ran Exploratory Data Analysis or EDA (checking summary tables and simple charts first to see how numbers behave before training any model). Then we followed three straightforward steps.

### 1. Putting income and spending on the same scale

K-Means decides which shoppers look alike by measuring Euclidean distance (the straight-line distance between two dots on a flat graph, measured the exact same way as using a ruler):

$$d(p, q) = \\sqrt{\\sum_{i=1}^{n} (p_i - q_i)^2}$$

Because yearly income ranges from 15 to 137 while spending score runs from 1 to 99, income has slightly larger variance (a quick number describing how widely spread out the values in a column are around their middle average). To stop dollar numbers from pulling distances harder than spending scores, we run `StandardScaler` (a cleanup helper that puts every column onto the same scale so big dollar values never bully small scores). It applies Z-score standardization (shifting numbers so their average becomes zero and typical spread equals one, letting very different units compare fairly):

$$z = \\frac{x - \\mu}{\\sigma}$$

### 2. Picking the right number of groups

The group count $K$ is a hyperparameter (a setting you choose before training starts, like deciding ahead of time how many customer groups to make). Instead of guessing, we tested every count from 2 up to 10 using two checks:

- Elbow Method (a chart trick where you plot clustering errors against group counts and pick the sharp bend where progress slows): We tracked Within-Cluster Sum of Squares or WCSS (also called inertia, the total squared distance from each shopper to their group center where smaller numbers mean tighter groups). The sharp bend sits right at $K = 5$ (error drops to 65.57 and flattens out afterward).
- Silhouette score (a score from negative one to one measuring how tightly points fit in their own group versus neighboring groups): $K = 5$ hits the highest score of 0.555, meaning the five pockets are distinct and rarely overlap.

### 3. Training the model

We ran K-Means with `k-means++` (a smart starting method that spreads the initial group centers far apart so the model avoids bad guesses) until each centroid (the exact middle point of a cluster, found by averaging the coordinates of every shopper inside that group) settled in place.

---

## Charts and what we found

All figures below were exported at 300 DPI (a sharpness setting counting how many tiny ink dots fit inside one inch, where 300 gives clean printable charts).

### 1. First look at age, income, and spending score
![Spread of age, income, and spending score](assets/01_feature_distributions.png)

Each bar chart overlays a Kernel Density Estimate or KDE (a smooth curve drawn over a bar chart that makes it much easier to see where most values pile up). Most shoppers sit between ages 25 and 45, earn around \$50k to \$80k, and score near the middle 40 to 60 range.

### 2. How the three columns move together
![Correlation matrix](assets/02_correlation_heatmap.png)

This correlation matrix (a grid showing how strongly each pair of columns moves together, from opposite directions to moving in lockstep) uses Pearson correlation (a score from negative one to positive one telling whether two columns tend to rise or drop together). Age and Spending Score sit at -0.33, showing that younger shoppers tend to spend a little more, while income and spending sit at 0.01 because people fall into distinct spending pockets rather than a straight line.

### 3. Why five groups beat every other option
![Elbow and Silhouette checks](assets/03_elbow_silhouette_tuning.png)

### 4. The five shopper pockets
![Five customer groups](assets/04_kmeans_clusters_2d.png)

### 5. Comparing age, income, and spending across groups
![Group averages bar chart](assets/05_cluster_radar_profiles.png)

---

## The five customer groups

| Group ID | Nickname | Shoppers | Avg Age | Avg Income | Avg Score | How the mall can reach them |
|---|---|---|---|---|---|---|
| **0** | Everyday crowd | 81 | 42.7 | \$55.3k | 49.5 | Largest steady base. Keep them visiting with holiday sales, family deals, and standard reward cards. |
| **1** | VIP shoppers | 39 | 32.7 | \$86.5k | 82.1 | Big earners who love spending. Offer early collection previews, VIP events, and personal style help. |
| **2** | Impulse buyers | 22 | 25.3 | \$25.7k | 79.4 | Mostly young shoppers in their mid-20s buying heavily on modest incomes. Social media promos and installment plans fit best. |
| **3** | Careful savers | 35 | 41.1 | \$88.2k | 17.1 | High earners who rarely buy at the mall. Pitch long product warranties, durable quality, and clear value. |
| **4** | Budget shoppers | 23 | 45.2 | \$26.3k | 20.9 | Tight budgets and cautious buying habits. Share clearance deals, grocery specials, and discount coupons. |

---

## Slides and viva cheat sheet

Everything you need for the class presentation is in `presentation/`:
- [`presentation/Project_Presentation.pptx`](presentation/Project_Presentation.pptx): Editable 6-slide widescreen deck built with `python-pptx` (a Python library for generating PowerPoint files directly from code).
- [`presentation/Project_Presentation.pdf`](presentation/Project_Presentation.pdf): Clean 6-slide PDF deck safe for any classroom projector.
- [`presentation/Viva_Quick_Reference.pdf`](presentation/Viva_Quick_Reference.pdf): A 1-page cheat sheet with core formulas, dataset facts, and answers to five common viva questions.

---

## Files in this repo

```
ml-mini-proj-uni/
├── assets/                               # Five 300 DPI PNG charts
├── data/
│   └── Mall_Customers.csv                # Verified 200-row dataset
├── presentation/
│   ├── Project_Presentation.pptx         # Editable 6-slide PowerPoint deck
│   ├── Project_Presentation.pdf          # Projector-ready 6-slide PDF
│   └── Viva_Quick_Reference.pdf          # 1-page oral viva cheat sheet
├── scripts/
│   ├── generate_assets.py                # Generates all 5 PNG charts
│   ├── generate_ppt.py                   # Builds the PowerPoint file
│   ├── generate_pdf.py                   # Builds both PDF documents
│   └── build_notebook.py                 # Builds the Jupyter notebook
├── project_notebook.ipynb                # Executed notebook with inline outputs
├── requirements.txt                      # Python package list
├── .gitignore                            # Files Git should ignore
├── context.md                            # Project notes and architecture
├── features_implemented.md               # What is built and verified
├── tracker.md                            # Work handoff log
└── README.md                             # Project guide (this file)
```

---

## How to run it yourself

### Option 1: Open in Google Colab
Click the badge below to open [`project_notebook.ipynb`](project_notebook.ipynb) in your browser and run every cell from top to bottom:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ritammondal-arch/ml-mini-proj-uni/blob/main/project_notebook.ipynb)

### Option 2: Run on your own computer
1. Clone this repository:
   ```bash
   git clone https://github.com/ritammondal-arch/ml-mini-proj-uni.git
   cd ml-mini-proj-uni
   ```
2. Create a virtual environment (an isolated folder holding Python packages for just this project so nothing clashes globally) and activate it:
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Mac / Linux:
   source venv/bin/activate
   ```
3. Install the required packages (we use `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `python-pptx`, and `reportlab`):
   ```bash
   pip install -r requirements.txt
   ```
4. Open the Jupyter Notebook (an interactive file format mixing runnable Python code blocks, plain English notes, and charts in one scrolling page):
   ```bash
   jupyter notebook project_notebook.ipynb
   ```
5. Or rebuild all charts and slides from scratch using the helper scripts:
   ```bash
   python scripts/generate_assets.py
   python scripts/generate_ppt.py
   python scripts/generate_pdf.py
   ```

---

## Team members

Course: CSE, Artificial Intelligence and Machine Learning (Section F1), 2026 to 2027.

| Name | Student ID / Roll No. | What they worked on |
|---|---|---|
| **Student 1** | `2024-CSE-001` | K-Means model training and group count tuning |
| **Student 2** | `2024-CSE-002` | Data loading, cleanup, and scaling |
| **Student 3** | `2024-CSE-003` | Exploratory charts and summary numbers |
| **Student 4** | `2024-CSE-004` | Slides, PDF exports, and viva cheat sheet |

---

## License
Licensed under the MIT License. See [LICENSE](LICENSE) for details.
