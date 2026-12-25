
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


# Load the three input files
extractions = pd.read_csv(OUTPUTS / "extraction_results.csv")
tickets = pd.read_csv(DATA / "clean" / "tickets.csv")
churn = pd.read_csv(OUTPUTS / "churn_scores.csv")


# Inspect their structures
for name, df in [
    ("EXTRACTIONS", extractions),
    ("TICKETS", tickets),
    ("CHURN SCORES", churn)
]:
    print(f"\n--- {name} ---")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head(3).to_string(index=False))
