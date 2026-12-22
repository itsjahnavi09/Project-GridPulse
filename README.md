# ⚡ GridPulse – Electricity Consumption Analytics

GridPulse is an interactive data analytics dashboard designed to
analyze household electricity consumption patterns, identify peak
and off-peak usage hours, and estimate potential electricity
cost savings.

Developed as part of the Fundamentals of Data Analytics course,
the application transforms raw electricity consumption data into
meaningful insights through data preprocessing, statistical
analysis, and visualization.

## Application Screenshots

### Dashboard Overview
![Dashboard](screenshots/Dashboard.png)

### Consumption Analysis
![Consumption Charts](screenshots/screenshots/Consumption-patterns.jpeg)

### Processed Data
![Processed Data](screenshots/Processed-Data.png)

## Features

- Automatic dataset downloading and extraction
- Missing value handling and duplicate removal
- Electricity consumption pattern analysis
- Peak and off-peak hour identification
- Daily and hourly consumption visualization
- Weekday versus weekend consumption comparison
- Low, medium, and high power consumption classification
- Estimated electricity cost-saving analysis
- Interactive dashboard with processed data preview

## Tech Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| User Interface | Gradio |
| Version Control | Git and GitHub |

## Dataset

The project uses the Individual Household Electric Power
Consumption dataset from the UCI Machine Learning Repository.

The dataset is automatically downloaded and extracted when
the application is launched for the first time.

## Data Processing Workflow

1. Download and extract the dataset.
2. Handle missing and invalid values.
3. Remove duplicate records.
4. Convert date and time into timestamp-based features.
5. Extract hourly, daily and weekday/weekend information.
6. Categorize power consumption levels.
7. Analyze consumption patterns and visualize results.

## Visualizations

- Daily electricity consumption trend
- Average hourly electricity consumption
- Power consumption category distribution
- Weekday versus weekend electricity consumption

## Cost-Saving Analysis

The application identifies peak usage hours and estimates
potential savings by comparing the cost of electricity usage
during peak and off-peak periods.

Illustrative electricity tariffs:

- Peak rate: ₹8 per kWh
- Off-peak rate: ₹5 per kWh

These rates are assumed for demonstration purposes and do not
represent verified electricity tariff rates.

## Project Structure

```text
Project-GridPulse/
├── app.py
├── requirements.txt
├── README.md
└── data/              # Automatically generated locally
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/itsjahnavi09/Project-GridPulse.git
cd Project-GridPulse
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

Open the local dashboard at:

http://localhost:7860

Click **Show Final Dashboard** to view the analysis.

An internet connection is required on the first launch to
download the dataset.

## Future Scope

- Electricity consumption forecasting
- User-defined electricity tariff rates
- Date-range and consumption filters
- Smart energy usage recommendations
- Integration with real-time smart meter data

## Limitations

The application analyzes historical household electricity
consumption data. The cost-saving estimates are illustrative
and depend on the assumed tariffs and consumption patterns.
