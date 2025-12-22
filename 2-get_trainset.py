import pandas as pd
import numpy as np
import os
from sklearn.utils import shuffle

# ===============================
# 参数配置
# ===============================
data_dir = "train_100_events"  # 数据存放路径
endlets_dir  = "pt1000"
event_list = [1000, 1003, 1006, 1009, 1012,1015,1018,1021,1024,1027]   # 需要合并的 event 编号
neg_ratio = 10  # 负样本数 = 正样本数 × neg_ratio

all_data = []

# ===============================
# 遍历每个事件，提取样本
# ===============================
for evt in event_list:
    print(f"\n=== Processing event {evt} ===")

    doublets_file = os.path.join(data_dir, f"event00000{evt}-doublets.csv")
    hits_file = os.path.join(data_dir, f"event00000{evt}-hits.csv")
    final_doublets_file = os.path.join(endlets_dir, f"event00000{evt}-endlets.csv")

    # 1️⃣ 加载数据
    doublets_df = pd.read_csv(doublets_file)
    hits_df = pd.read_csv(hits_file)
    final_doublets_df = pd.read_csv(final_doublets_file)
    print(f"Loaded {len(doublets_df)} doublets, {len(final_doublets_df)} label=1")

    # 2️⃣ 构造标签
    final_doublets_df["label"] = 1
    neg_n = len(final_doublets_df) * neg_ratio
    doublets_neg = doublets_df.sample(n=neg_n, random_state=evt)
    doublets_neg["label"] = 0

    merged_df = pd.concat([final_doublets_df, doublets_neg])
    merged_df = merged_df.drop_duplicates(subset=["start", "end"], keep="first")

    # 3️⃣ 合并 hits 坐标
    merged_df = merged_df.merge(hits_df[["hit_id", "x", "y", "z"]],
                                left_on="start", right_on="hit_id", how="left")
    merged_df.rename(columns={"x":"start_x","y":"start_y","z":"start_z"}, inplace=True)
    merged_df = merged_df.merge(hits_df[["hit_id", "x", "y", "z"]],
                                left_on="end", right_on="hit_id", how="left")
    merged_df.rename(columns={"x":"end_x","y":"end_y","z":"end_z"}, inplace=True)
    merged_df.dropna(subset=["start_x","start_y","start_z","end_x","end_y","end_z"], inplace=True)

    # 4️⃣ 构造特征
    merged_df["dx"] = merged_df["end_x"] - merged_df["start_x"]
    merged_df["dy"] = merged_df["end_y"] - merged_df["start_y"]
    merged_df["dz"] = merged_df["end_z"] - merged_df["start_z"]
    merged_df["r1"] = np.sqrt(merged_df["start_x"]**2 + merged_df["start_y"]**2)
    merged_df["r2"] = np.sqrt(merged_df["end_x"]**2 + merged_df["end_y"]**2)
    merged_df["drz"] = merged_df["dz"] / (merged_df["r2"] - merged_df["r1"] + 1e-6)
    merged_df["phi1"] = np.arctan2(merged_df["start_y"], merged_df["start_x"])
    merged_df["phi2"] = np.arctan2(merged_df["end_y"], merged_df["end_x"])
    merged_df["dphi"] = merged_df["phi2"] - merged_df["phi1"]
    merged_df["theta1"] = np.arctan2(merged_df["r1"], merged_df["start_z"])
    merged_df["theta2"] = np.arctan2(merged_df["r2"], merged_df["end_z"])
    merged_df["dtheta"] = merged_df["theta2"] - merged_df["theta1"]
    merged_df["distance"] = np.sqrt(merged_df["dx"]**2 + merged_df["dy"]**2 + merged_df["dz"]**2)
    merged_df["length_ratio"] = merged_df["r2"] / (merged_df["r1"] + 1e-6)

    # "start_x","start_y","start_z",
    feature_cols = [
        "dx", "dy", "dz", "r1", "r2", "drz", "dphi", "dtheta", 
        "distance", "length_ratio"
    ]

    # 保留关键字段
    merged_df = merged_df[["start", "end", "label"] + feature_cols]
    merged_df["event"] = evt  # 可追踪样本来源事件

    all_data.append(merged_df)
    print(f"✅ Event {evt} processed: {len(merged_df)} samples.")

# ===============================
# 合并所有事件数据
# ===============================
final_dataset = pd.concat(all_data)
final_dataset = shuffle(final_dataset, random_state=42).reset_index(drop=True)

print("\n=== ✅ All events combined ===")
print(final_dataset["label"].value_counts())

# 保存最终大数据集
output_path = os.path.join(data_dir, "ten_events_dataset1010.csv")
final_dataset.to_csv(output_path, index=False)
print(f"✅ Merged dataset saved to {output_path}")
