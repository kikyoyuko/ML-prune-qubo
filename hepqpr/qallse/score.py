"""TrackML scoring metric.

This file is originally from the https://github.com/LAL/trackml-library repo.
It has been slightly modified to fit into the current project structure.
"""

__authors__ = [
    "Sabrina Amrouche",
    "David Rousseau",
    "Moritz Kiehn",
    "Ilija Vukotic",
    "Yan Wang",
]

import numpy as np
import pandas


def _analyze_tracks(truth, submission):
    """Compute the majority particle, hit counts, and weight for each track.

    Parameters
    ----------
    truth : pandas.DataFrame
        Truth information. Must have hit_id, particle_id, and weight columns.
    submission : pandas.DataFrame
        Proposed hit/track association. Must have hit_id and track_id columns.

    Returns
    -------
    pandas.DataFrame
        Contains track_id, nhits, major_particle_id, major_particle_nhits,
        major_nhits, and major_weight columns.
    """
    # true number of hits for each particle_id
    particles_nhits = truth["particle_id"].value_counts(sort=False)
    total_weight = truth["weight"].sum()
    # combined event with minimal reconstructed and truth information
    event = pandas.merge(
        truth[["hit_id", "particle_id", "weight"]],
        submission[["hit_id", "track_id"]],
        on=["hit_id"],
        how="left",
        validate="one_to_one",
    )
    event.drop("hit_id", axis=1, inplace=True)
    event.sort_values(by=["track_id", "particle_id"], inplace=True)

    # ASSUMPTIONs: 0 <= track_id, 0 <= particle_id

    tracks = []
    # running sum for the reconstructed track we are currently in
    rec_track_id = -1
    rec_nhits = 0
    # running sum for the particle we are currently in (in this track_id)
    cur_particle_id = -1
    cur_nhits = 0
    cur_weight = 0
    # majority particle with most hits up to now (in this track_id)
    maj_particle_id = -1
    maj_nhits = 0
    maj_weight = 0

    for hit in event.itertuples(index=False):
        # we reached the next track so we need to finish the current one
        if (rec_track_id != -1) and (rec_track_id != hit.track_id):
            # could be that the current particle is the majority one
            if maj_nhits < cur_nhits:
                maj_particle_id = cur_particle_id
                maj_nhits = cur_nhits
                maj_weight = cur_weight
            # store values for this track
            tracks.append(
                (
                    rec_track_id,
                    rec_nhits,
                    maj_particle_id,
                    particles_nhits[maj_particle_id],
                    maj_nhits,
                    maj_weight / total_weight,
                )
            )

        # setup running values for next track (or first)
        if rec_track_id != hit.track_id:
            rec_track_id = hit.track_id
            rec_nhits = 1
            cur_particle_id = hit.particle_id
            cur_nhits = 1
            cur_weight = hit.weight
            maj_particle_id = -1
            maj_nhits = 0
            maj_weights = 0
            continue

        # hit is part of the current reconstructed track
        rec_nhits += 1

        # reached new particle within the same reconstructed track
        if cur_particle_id != hit.particle_id:
            # check if last particle has more hits than the majority one
            # if yes, set the last particle as the new majority particle
            if maj_nhits < cur_nhits:
                maj_particle_id = cur_particle_id
                maj_nhits = cur_nhits
                maj_weight = cur_weight
            # reset runnig values for current particle
            cur_particle_id = hit.particle_id
            cur_nhits = 1
            cur_weight = hit.weight
        # hit belongs to the same particle within the same reconstructed track
        else:
            cur_nhits += 1
            cur_weight += hit.weight

    # last track is not handled inside the loop
    if maj_nhits < cur_nhits:
        maj_particle_id = cur_particle_id
        maj_nhits = cur_nhits
        maj_weight = cur_weight
    # store values for the last track
    tracks.append(
        (
            rec_track_id,
            rec_nhits,
            maj_particle_id,
            particles_nhits[maj_particle_id],
            maj_nhits,
            maj_weight / total_weight,
        )
    )

    cols = [
        "track_id",
        "nhits",
        "major_particle_id",
        "major_particle_nhits",
        "major_nhits",
        "major_weight",
    ]
    return pandas.DataFrame.from_records(tracks, columns=cols)


def analyze_missed_particle_doublets(truth, doublets_df, missed_particles):
    """
    Analyze the matching of missed particles in candidate doublets.

    Parameters
    ---------
    truth : pd.DataFrame
        Contains fields like hit_id, particle_id, volume_id, layer_id, etc.
    doublets_df : pd.DataFrame
        Candidate doublets containing start and end columns.
    missed_particles : set or list
        Set of missed particle IDs.
    """

    # -----------------------------
    # 定义径向层顺序映射
    # -----------------------------
    layer_order = {
        (8, 2): 1,
        (8, 4): 2,
        (8, 6): 3,
        (8, 8): 4,
        (13, 2): 5,
        (13, 4): 6,
        (13, 6): 7,
        (13, 8): 8,
        (17, 2): 9,
        (17, 4): 10,
    }

    # -----------------------------
    # 1️⃣ 提取漏检粒子的 hits
    # -----------------------------
    missed_hits = truth[truth["particle_id"].isin(missed_particles)].copy()

    # 计算层顺序
    missed_hits["layer_rank"] = missed_hits.apply(
        lambda row: layer_order.get((row["volume_id"], row["layer_id"]), 999), axis=1
    )

    # 按粒子排序
    missed_hits_sorted = missed_hits.sort_values(["particle_id", "layer_rank"])

    # -----------------------------
    # 2️⃣ 为每个粒子生成真实 doublets
    # -----------------------------
    true_doublets = []
    for pid, group in missed_hits_sorted.groupby("particle_id"):
        hits = list(group["hit_id"])
        for i in range(len(hits) - 1):
            true_doublets.append(
                {"particle_id": pid, "start": hits[i], "end": hits[i + 1]}
            )

    true_doublets_df = pandas.DataFrame(true_doublets)
    if true_doublets_df.empty:
        print("⚠️ 未生成任何真实 doublets，请检查输入数据。")
        return None

    # -----------------------------
    # 3️⃣ 判断是否存在于 candidate doublets
    # -----------------------------
    # 使用集合加速匹配（比逐行apply快得多）
    candidate_set = set(zip(doublets_df["start"], doublets_df["end"]))
    true_doublets_df["in_doublets"] = list(
        map(
            lambda x: (x["start"], x["end"]) in candidate_set,
            true_doublets_df.to_dict("records"),
        )
    )

    # -----------------------------
    # 4️⃣ 统计每个粒子的匹配情况
    # -----------------------------
    stats = (
        true_doublets_df.groupby("particle_id")
        .agg(
            total_doublets=("in_doublets", "size"),
            matched_doublets=("in_doublets", "sum"),
        )
        .reset_index()
    )

    stats["match_ratio"] = stats["matched_doublets"] / stats["total_doublets"]

    # -----------------------------
    # 5️⃣ 统计匹配 doublets < 4 的粒子
    # -----------------------------
    low_match_particles = stats[stats["matched_doublets"] < 4]
    num_low_match = len(low_match_particles)

    print(f"✅ 匹配 doublets 数量小于 4 的漏检粒子数: {num_low_match}")
    print(f"✅ 总漏检粒子数: {len(stats)}")

    return num_low_match


def score_event(
    truth, submission, hits_df=None
) -> tuple[float, float, float, float, float]:
    """Compute the TrackML event score for a single event.

    Parameters
    ----------
    truth : pandas.DataFrame
        Truth information. Must have hit_id, particle_id, and weight columns.
    submission : pandas.DataFrame
        Proposed hit/track association. Must have hit_id and track_id columns.

    Returns
    -------
    tuple(float, float, float, float, float)
        Returns a tuple containing:
        - total major weight of good tracks
        - recall of particles with weight > 0
        - ratio of good tracks
        - ratio of perfect tracks
        - ratio of real tracks
    """

    tracks = _analyze_tracks(truth, submission)
    # 假设 tracks 是 _analyze_tracks 的返回结果
    duplicates = tracks["major_particle_id"].value_counts()
    repeated_particles = duplicates[duplicates > 1]

    print(f"重复的 particle_id 数量：{len(repeated_particles)}")
    print("重复的 particle_id 及其出现次数：")
    print(repeated_particles)
    # tracks.to_csv("analyzed_tracks1014ds100.csv", index=False)
    purity_rec = np.true_divide(tracks["major_nhits"], tracks["nhits"])
    purity_maj = np.true_divide(tracks["major_nhits"], tracks["major_particle_nhits"])
    good_track = (0.5 <= purity_rec) & (0.5 <= purity_maj)
    prefect_track = (1.0 == purity_rec) & (1.0 == purity_maj)
    real_track = 1.0 == purity_rec
    num_prefect_tracks = prefect_track.sum()  # 布尔数组求和即为 True 的数量
    num_real_tracks = real_track.sum()  # 布尔数组求和即为 True 的数量

    total_tracks = len(tracks) - 1  # 去掉track_id = 0
    num_good_tracks = good_track.sum()  # 布尔数组求和即为 True 的数量
    good_ratio = num_good_tracks / total_tracks if total_tracks > 0 else 0.0
    prefect_ratio = num_prefect_tracks / total_tracks if total_tracks > 0 else 0.0
    real_ratio = num_real_tracks / total_tracks if total_tracks > 0 else 0.0
    filtered = truth[(truth["weight"] > 0)]

    # 1. 获取所有重建轨迹中的主导粒子 ID
    major_pids = tracks["major_particle_id"].unique()

    # 2. 在 truth 中筛选出这些粒子的 hits
    matched_truth_hits = truth[truth["particle_id"].isin(major_pids)]

    # 3. 计算这些 hits 的权重总和
    total_weight_found = matched_truth_hits["weight"].sum()

    print(f"重建轨迹中涉及的真实粒子的总权重为：{total_weight_found:.4f}")
    # 去重后计数
    num_valid_particles = filtered["particle_id"].nunique()
    print(
        "total_tracks,num_good_tracks,num_valid_particles",
        total_tracks,
        num_good_tracks,
        num_valid_particles,
    )

    # 1. 从 truth 中筛选出 weight > 0 的真实 hits（排除 noise）
    truth_valid = truth[(truth["weight"] > 0) & (truth["particle_id"] != 0)]

    # 2. 获取这些 hits 中的唯一真实粒子 ID
    true_particles = set(truth_valid["particle_id"].unique())

    # 3. 获取 tracks 中的主导粒子 ID（即被重建识别的粒子）
    reconstructed_particles = set(tracks["major_particle_id"].unique())
    # 4. 取差集：没有被识别出来的真实粒子
    missed_particles = true_particles - reconstructed_particles

    if hits_df is not None:
        layer_list = [
            (8, 2),
            (8, 4),
            (8, 6),
            (8, 8),
            (13, 2),
            (13, 4),
            (13, 6),
            (13, 8),
            (17, 2),
            (17, 4),
        ]
        layer_to_idx = {layer: idx for idx, layer in enumerate(layer_list)}
        hits_df["det_layer"] = list(zip(hits_df["volume_id"], hits_df["layer_id"]))
        # 映射到连续整数 [0..9]
        hits_df["layer_idx"] = hits_df["det_layer"].map(layer_to_idx)

        missed_truth = truth_valid[truth_valid["particle_id"].isin(missed_particles)]

        missed_hits = missed_truth.merge(
            hits_df[["hit_id", "volume_id", "layer_id"]], on="hit_id", how="left"
        )
        # 形成 det_layer 列
        missed_hits["det_layer"] = list(
            zip(missed_hits["volume_id"], missed_hits["layer_id"])
        )

        # 映射为连续整数层 idx
        missed_hits["layer_idx"] = missed_hits["det_layer"].map(layer_to_idx)

        filtered_missed_particles = []

        for pid in missed_particles:
            layers = missed_hits.loc[
                missed_hits["particle_id"] == pid, "layer_idx"
            ].unique()
            layers = np.sort(layers)

            max_run = 1
            current_run = 1

            for i in range(1, len(layers)):
                if layers[i] == layers[i - 1] + 1:
                    current_run += 1
                else:
                    max_run = max(max_run, current_run)
                    current_run = 1

            max_run = max(max_run, current_run)

            if max_run < 5:
                filtered_missed_particles.append(pid)

        num_missed_particles = len(missed_particles) - len(filtered_missed_particles)

    # 5. 统计数量
    num_missed_particles = len(missed_particles)
    all_weight_particles = len(true_particles)

    print(
        f"在 truth 中 weight>0 但没有被重建命中的真实粒子数量：{num_missed_particles}"
    )

    return (
        tracks["major_weight"][good_track].sum(),
        (all_weight_particles - num_missed_particles) / all_weight_particles,
        good_ratio,
        prefect_ratio,
        real_ratio,
    )
