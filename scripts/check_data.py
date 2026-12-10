"""Print a concise raw-data profile using project-relative paths."""

import argparse
import pandas as pd
from pipeline_config import paths_for


def check_data(subject: str = "mat") -> dict:
    paths = paths_for(subject)
    df = pd.read_csv(paths["raw"], sep=";")
    result = {"subject": subject, "shape": df.shape, "missing_values": int(df.isna().sum().sum()),
              "duplicate_rows": int(df.duplicated().sum())}
    print(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=("mat", "por"), default="mat")
    check_data(parser.parse_args().subject)
