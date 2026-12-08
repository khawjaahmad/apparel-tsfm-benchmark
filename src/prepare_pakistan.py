"""Download Pakistan's Largest E-commerce Dataset (Kaggle) and build daily fashion-unit series."""
import kagglehub, pandas as pd
from config import PROCESSED

path = kagglehub.dataset_download("zusmani/pakistans-largest-ecommerce-dataset")
df = pd.read_csv(f"{path}/Pakistan Largest Ecommerce Dataset.csv", low_memory=False)
df = df.dropna(subset=["item_id", "created_at"])
df["date"] = pd.to_datetime(df["created_at"], errors="coerce").dt.normalize()
df["qty_ordered"] = pd.to_numeric(df["qty_ordered"], errors="coerce")
df = df[df["status"].isin(["complete", "received"])].dropna(subset=["date"])   # fulfilled orders only
cats = sorted(c for c in df["category_name_1"].dropna().unique() if "Fashion" in c or "Kids" in c)
df = df[df["category_name_1"].isin(cats)]
daily = df.groupby(["category_name_1", "date"])["qty_ordered"].sum().rename("target").reset_index()
daily.columns = ["id", "timestamp", "target"]
total = daily.groupby("timestamp")["target"].sum().reset_index().assign(id="All fashion")
daily = pd.concat([daily, total])
end = pd.Timestamp("2018-08-26")  # 27 Aug 2018 is a partial final day
grid = pd.MultiIndex.from_product([sorted(daily["id"].unique()), pd.date_range(daily["timestamp"].min(), end, freq="D")],
                                  names=["id", "timestamp"])
daily = daily.set_index(["id", "timestamp"]).reindex(grid, fill_value=0).reset_index()
daily.to_csv(PROCESSED / "pakistan_ecom.csv", index=False)
print("categories:", cats, "| rows:", len(daily), "|", daily.timestamp.min().date(), "to", daily.timestamp.max().date())
