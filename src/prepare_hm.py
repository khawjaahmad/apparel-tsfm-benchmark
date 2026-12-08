"""Download H&M transactions (public parquet mirror on Kaggle) and build daily unit counts per group."""
import numpy as np, pandas as pd, pyarrow.parquet as pq, kagglehub
from config import PROCESSED

path = kagglehub.dataset_download("derrickmwiti/hm-personalized-fashion-recommendations")
art = pq.read_table(f"{path}/articles.parquet", columns=["article_id", "product_group_name", "index_group_name"]).to_pandas()
art = art.sort_values("article_id"); ids = art["article_id"].to_numpy()
tx = pq.read_table(f"{path}/transactions_train.parquet", columns=["t_dat", "article_id"], read_dictionary=["t_dat"])
dates = tx.column("t_dat").combine_chunks()
d_idx = dates.indices.to_numpy(zero_copy_only=False).astype(np.int64)
d_lab = np.array(dates.dictionary.to_pylist())
pos = np.searchsorted(ids, tx.column("article_id").to_numpy()); del tx
for level, out in [("index_group_name", "hm_index"), ("product_group_name", "hm_product")]:
    cats, codes = np.unique(art[level].to_numpy(), return_inverse=True)
    cnt = np.bincount(d_idx * len(cats) + codes[pos], minlength=len(d_lab) * len(cats)).reshape(len(d_lab), len(cats))
    wide = pd.DataFrame(cnt, index=pd.to_datetime(d_lab), columns=cats).sort_index().asfreq("D", fill_value=0)
    if level == "product_group_name":  # keep product groups with >= 300k units, drop 'Unknown'
        keep = [c for c in wide.columns if wide[c].sum() >= 300_000 and c != "Unknown"]
        wide = wide[keep]
    long = wide.stack().rename("target").reset_index()
    long.columns = ["timestamp", "id", "target"]
    long[["id", "timestamp", "target"]].to_csv(PROCESSED / f"{out}.csv", index=False)
    print(out, list(wide.columns), wide.index.min().date(), "to", wide.index.max().date())
