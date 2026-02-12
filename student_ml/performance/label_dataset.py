import pandas as pd

# Match views.py: real-life constraints
MAX_STUDY_HOURS_PER_DAY = 12
MIN_SLEEP_HOURS = 4
MAX_SLEEP_HOURS = 12
HOURS_IN_DAY = 24


def classify_pattern(row):
    """
    Rule-based classification: 'normal' vs 'abnormal' using the same real-life
    rules as the API (24h day, realistic study hours, healthy sleep range).
    """
    hours = row["Hours Studied"]
    prev = row["Previous Scores"]
    sleep = row["Sleep Hours"]
    papers = row["Sample Question Papers Practiced"]

    if hours <= 0 or hours > MAX_STUDY_HOURS_PER_DAY:
        return "abnormal"
    if sleep < MIN_SLEEP_HOURS or sleep > MAX_SLEEP_HOURS:
        return "abnormal"
    if prev < 0 or prev > 100:
        return "abnormal"
    if papers < 0:
        return "abnormal"
    if hours + sleep > HOURS_IN_DAY:
        return "abnormal"

    return "normal"


def label_dataset(
    input_path: str = "Student_Performance.csv",
    output_path: str = "Student_Performance_labeled.csv",
):
    """
    Load the original dataset, add a 'PatternCategory' column with
    values 'normal' / 'abnormal', and save a new labeled CSV.

    Run from the project root where manage.py lives:
        cd student_ml
        python -m performance.label_dataset
    """
    df = pd.read_csv(input_path)

    # Apply classification row-by-row
    df["PatternCategory"] = df.apply(classify_pattern, axis=1)

    df.to_csv(output_path, index=False)
    print(f"Labeled dataset saved to: {output_path}")


if __name__ == "__main__":
    label_dataset()

