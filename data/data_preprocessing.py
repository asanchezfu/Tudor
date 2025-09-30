import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file into a pandas DataFrame."""

    return pd.read_csv(file_path)

def remove_odds_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns related with odds."""
    
    odds_keywords = ["B365", "BW", "IW", "LB", "PS", "WH", "VC", 
                     "Max", "Avg", "AH", "CA", ">2.5", "<2.5"]
    cols_to_drop = [col for col in df.columns if any(keyword in col for keyword in odds_keywords)]
    return df.drop(columns=cols_to_drop)

def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date column to datetime format and normalize to remove time component."""
    
    if "Date" in df.columns:
        df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.drop(columns=["Date"])
    return df

def normalize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces abbreviated team names with full standardized names.
    """
    TEAM_NAME_MAP = {
        "Man City": "Manchester City",
        "Man United": "Manchester United",
        "Nott'm Forest": "Nottingham Forest"
    }

    if "HomeTeam" in df.columns:
        df["HomeTeam"] = df["HomeTeam"].replace(TEAM_NAME_MAP)
    if "AwayTeam" in df.columns:
        df["AwayTeam"] = df["AwayTeam"].replace(TEAM_NAME_MAP)

    return df


def preprocess_data(file_path: str, output_path: str = "clean_matches.csv"):
    """Load, clean, and save the preprocessed data."""
    
    df = load_data(file_path)
    df = remove_odds_columns(df)
    df = normalize_dates(df)
    df = normalize_team_names(df)
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")

if __name__ == "__main__":
    preprocess_data("pre-processed/originalS23-24.csv", "clean_matches.csv")