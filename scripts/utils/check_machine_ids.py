"""
check_machine_ids.py
--------------------
Reads the cached Open Images classes.csv and prints machine IDs
for vehicle-related labels so we can confirm the correct IDs.
Run this once to verify before running download_dataset.py.
"""
from pathlib import Path
import csv

CLASSES_CSV = Path.home() / "fiftyone" / "open-images-v7" / "train" / "metadata" / "classes.csv"

search_terms = ["bus", "truck", "car", "automobile", "bicycle", "bike", "motorcycle", "vehicle"]

print(f"Reading: {CLASSES_CSV}\n")
matches = []
with open(CLASSES_CSV, newline="", encoding="utf-8") as f:
    for row in csv.reader(f):
        if len(row) >= 2:
            mid, label = row[0].strip(), row[1].strip()
            if any(t in label.lower() for t in search_terms):
                matches.append((mid, label))

for mid, label in sorted(matches, key=lambda x: x[1]):
    print(f"  {mid:20s}  {label}")
