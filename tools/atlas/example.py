# pip install pyarrow numpy pillow
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

table = pq.read_table("PHerc1667-00.parquet")
row = table.slice(0, 1).to_pylist()[0]
shape = row["height"], row["width"]

side = {"+n": "pos", "-n": "neg", "": "pos"}[row["written_side"]]
ink = np.frombuffer(row[f"mean_{side}"], np.uint8).reshape(shape)
mask = np.frombuffer(row["mask"], np.uint8).reshape(shape)
p = np.where(mask > 0, (ink - 1.0) / 254, 0)

if side == "neg":      # seen from the back of the corpus' picture
    p = p[:, ::-1]
Image.fromarray((p * 255).astype(np.uint8)).save(row["id"] + ".png")
