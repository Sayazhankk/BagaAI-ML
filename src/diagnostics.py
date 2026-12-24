"""Paired error comparisons by product and city, using only saved holdout predictions."""
import pandas as pd
from . import config as C

def run():
    rows = pd.read_csv(C.REPORTS_DIR / "direct_backtest.csv")
    rows["absolute"] = (rows.forecast - rows.target).abs()
    rows["baseline"] = (rows.Price - rows.target).abs()
    rows["signed"] = rows.forecast - rows.target
    scores = rows.groupby(["h", "City", "Product"]).agg(
        n=("target", "size"), mae=("absolute", "mean"),
        naive_mae=("baseline", "mean"), bias=("signed", "mean")
    ).reset_index()
    scores["gain_kzt"] = scores.naive_mae - scores.mae
    scores.to_csv(C.REPORTS_DIR / "segments.csv", index=False)
    print(scores.assign(better=scores.gain_kzt>0).groupby("h").better.sum().to_dict())

if __name__ == "__main__":
    run()
