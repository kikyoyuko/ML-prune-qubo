import pandas as pd
import numpy as np

# ---------------------------
# 1. 读取数据
# ---------------------------

event_list = [1000, 1003, 1006, 1009, 1012,1015,1018,1021,1024,1027]
for ev in event_list:
    hits_file  = f"train_100_events/event{ev:09d}-hits.csv"
    truth_file = f"train_100_events/event{ev:09d}-truth.csv"

    print("Loading:", hits_file)

    # 读取
    hits = pd.read_csv(hits_file)
    truth = pd.read_csv(truth_file)

    # ---------------------------
    # 2. 合并 hits 与 truth
    # ---------------------------
    df = hits.merge(truth, on="hit_id", how="inner")

    # ---------------------------
    # 3. 计算横向动量 pT，并筛选 pT > 1.0 GeV
    # ---------------------------
    df["pt"] = np.sqrt(df["tpx"]**2 + df["tpy"]**2)
    df_sel = df[df["pt"] > 1.0].copy()   # ★ 用 copy() 根除警告

    # ---------------------------
    # 4. 自定义排序顺序 (volume_id, layer_id)
    # ---------------------------
    order = [
        (8,2), (8,4), (8,6), (8,8),
        (13,2), (13,4), (13,6), (13,8),
        (17,2), (17,4)
    ]

    order_map = {pair: i for i, pair in enumerate(order)}

    df_sel.loc[:, "order"] = df_sel.apply(
        lambda r: order_map.get((r["volume_id"], r["layer_id"])),
        axis=1
    )

    # 只保留在顺序列表中的 hits
    df_sel = df_sel.dropna(subset=["order"]).copy()

    # ---------------------------
    # 5. 生成 doublets（按给定顺序）
    # ---------------------------
    doublets = []

    for pid, group in df_sel.groupby("particle_id"):
        g = group.sort_values("order")
        g_unique = g.drop_duplicates(subset=["order"], keep="first")
    
        hit_ids = g_unique["hit_id"].values

        for i in range(len(hit_ids) - 1):
            doublets.append({
                "start": hit_ids[i],
                "end": hit_ids[i+1]
            })

    doublets_df = pd.DataFrame(doublets)

    # ---------------------------
    # 6. 保存结果
    # ---------------------------
    print(f"total has {len(doublets_df)} doublets")
    doublets_df.to_csv(f"pt1000/event{ev:09d}-endlets.csv", index=False)
    
print("完成！")


