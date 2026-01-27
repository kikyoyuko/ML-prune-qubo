import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, logging, random
import numpy as np
import pandas as pd
import joblib
import pickle
from os.path import join as path_join
import xgboost as xgb

from hepqpr.qallse.cli.func import *
from hepqpr.qallse import plotting
from hepqpr.qallse.seeding import generate_doublets
from hepqpr.qallse.qallse_d0 import QallseD0
from collections import defaultdict

from scipy.sparse import coo_array,csr_matrix
from mindquantum.algorithm.qaia import BSB
# ================================
# USER CONFIGURATION
# ================================

model_path = "models/mlp_doublets_model_cpu_12.pkl"
#trackml_path = "train_100_events"
trackml_path = "train_1"
#events = [2807,2808,2809,2810,2770,2812,2760,2782,2720]
events = [1063,1071,1054,1085,1094]#1011,1014,1037,1042,1059,1063,1071,1054,1085,1094
#events = list(range(1050, 1087, 3))
#dss = [8,17,34,52,69,87]
dss = [100]
threshold = 0.1
batch_size = 100_000

solver = 'neal'
solver_config = dict()

output_path = "results"
os.makedirs(output_path, exist_ok=True)
dump_config = dict(
    xplets_kwargs=dict(),  # use json or "pickle"
    qubo_kwargs=dict(w_marker=None, c_marker=None)  # save the real coefficients VS generic placeholders
)

# ====================================
# Create lightweight dataset
# ====================================

def compute_doublet_error_ratio_by_track_length(
    tracks,
    dw,
    min_len=5,
    max_len=10
):
    """
    统计不同轨迹长度下的错误 doublets 比例

    Parameters
    ----------
    tracks : iterable
        每个元素是一条轨迹（hit_id 列表或数组）
    dw : object
        具有 is_real_doublet(doublet) 方法的对象
    min_len, max_len : int
        统计的轨迹长度范围

    Returns
    -------
    error_ratios : dict
        {track_length: error_doublet_ratio}
    stats : dict
        原始统计数据 {L: {"total": int, "wrong": int}}
    """

    stats = defaultdict(lambda: {"total": 0, "wrong": 0})

    for track in tracks:
        nhits = len(track)

        if nhits < min_len or nhits > max_len:
            continue

        # 构造 doublets
        doublets = track_to_xplets(track, x=2)
        if not doublets:
            continue

        # 判断 doublet 是否真实
        status = [dw.is_real_doublet(d) for d in doublets]

        total = len(status)
        wrong = sum(not s for s in status)

        stats[nhits]["total"] += total
        stats[nhits]["wrong"] += wrong

    # 计算比例
    error_ratios = {}
    for L in range(min_len, max_len + 1):
        total = stats[L]["total"]
        wrong = stats[L]["wrong"]
        error_ratios[L] = wrong / total if total > 0 else 0.0

    return error_ratios, stats

def create_dataset_light(
    input_path: str,
    density: float = 0.1,
    min_hits_per_track: int = 5,
    high_pt_cut: float = 1.0,
    random_seed=None,
    double_hits_ok: bool = False,
    cut_double_hits = False,
    save_dataset = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    轻量级事件采样函数：从 TrackML 格式的 hits/truth/particles 文件中抽样生成子数据集。

    参数：
        input_path: 数据文件前缀路径（不含 -hits.csv 等后缀）
        density: 抽样密度比例（0~1）
        min_hits_per_track: 轨迹最少命中数（低于此值权重设为0）
        high_pt_cut: pT 截止值（低于此值权重设为0）
        random_seed: 随机种子（None 则自动生成）
        double_hits_ok: 是否允许同粒子重复命中层

    返回：
        new_hits, new_truth, new_particles —— 采样后的 DataFrame
    """
    BARREL_VOLUME_IDS = [8, 13, 17]

    if random_seed is None:
        random_seed = random.randint(0, 1 << 30)
    random.seed(random_seed)

    # ---------- Load data ----------
    
    if cut_double_hits:
        hits = pd.read_csv("hits_cleaned.csv").set_index("hit_id")
    else:
        hits = pd.read_csv(f"{input_path}-hits.csv").set_index("hit_id")
    truth = pd.read_csv(f"{input_path}-truth.csv").set_index("hit_id")
    particles = pd.read_csv(f"{input_path}-particles.csv").set_index("particle_id")
    # ---------- Merge hits + truth ----------
    df = hits.join(truth, how="inner")
    print(f"Loaded {len(df)} hits from {input_path}.")

    # ---------- Filter barrel hits ----------
    #df = df[hits["volume_id"].isin(BARREL_VOLUME_IDS)]
    df = df[df['volume_id'].isin(BARREL_VOLUME_IDS)]
    print(f"Filtered hits from barrel. Remaining hits: {len(df)}.")

    # ---------- Separate noise / signal ----------
    noise_df = df[df["particle_id"] == 0]
    df = df[df["particle_id"] != 0]
    if not double_hits_ok:
        df = df.drop_duplicates(["particle_id", "volume_id", "layer_id"])
        print(f"Dropped double hits. Remaining hits: {len(df)}.")

    # ---------- Sample tracks ----------
    num_tracks = int(df["particle_id"].nunique() * density)
    print("pre num_tracks",num_tracks)
    sampled_particle_ids = random.sample(df["particle_id"].unique().tolist(), num_tracks)
    df = df[df["particle_id"].isin(sampled_particle_ids)]

    # ---------- Sample noise ----------
    num_noise = int(len(noise_df) * density)
    sampled_noise_ids = random.sample(noise_df.index.tolist(), num_noise)
    noise_df = noise_df.loc[sampled_noise_ids]

    # ---------- Combine sampled results ----------
    new_hit_ids = df.index.tolist() + noise_df.index.tolist()
    new_hits = hits.loc[new_hit_ids]
    new_truth = truth.loc[new_hit_ids]
    new_particles = particles.loc[sampled_particle_ids]

    n_particles = (
    new_truth.loc[new_truth["weight"] > 0, "particle_id"]
    .nunique()
    )

    print("all tracks:",n_particles)
    # ---------- Fix truth weights ----------
    if high_pt_cut > 0:
        hpt_mask = np.sqrt(new_truth["tpx"] ** 2 + new_truth["tpy"] ** 2) > high_pt_cut
        new_truth.loc[~hpt_mask, "weight"] = 0

    n_particles = (
    new_truth.loc[new_truth["weight"] > 0, "particle_id"]
    .nunique()
    )

    print("1GeV tracks:",n_particles)

    if min_hits_per_track > 0:
        if double_hits_ok:
            # 只取需要的列
            volume_layer = new_hits[["volume_id","layer_id"]]

            # 索引是 hit_id，可以直接 join
            new_truth = new_truth.join(volume_layer, how="left")

            # 统计每个粒子经过的不同 (volume_id, layer_id) 层数
            cross_layer_count = new_truth.drop_duplicates(["particle_id","volume_id","layer_id"]).groupby("particle_id").size()
            short_particles = cross_layer_count[cross_layer_count < min_hits_per_track].index

            # 将短轨迹权重置为 0
            new_truth.loc[new_truth["particle_id"].isin(short_particles), "weight"] = 0
        else:
            short_tracks = new_truth.groupby("particle_id").filter(lambda g: len(g) < min_hits_per_track)
            new_truth.loc[short_tracks.index, "weight"] = 0
    
    n_particles = (
    new_truth.loc[new_truth["weight"] > 0, "particle_id"]
    .nunique()
    )

    print("1GeV & length>=5 tracks:",n_particles)

    new_truth["weight"] = new_truth["weight"] / new_truth["weight"].sum()
    if save_dataset:
            output_path  = "save_dataset/hits.csv"
            new_hits.reset_index().to_csv(output_path, index=False)
            #new_truth.to_csv(output_path + '-truth.csv', index=False)
            #new_particles.to_csv(output_path + '-particles.csv', index=False)

    print(len(new_hits))
    return (
        new_hits.reset_index(),
        new_truth.reset_index(),
        new_particles.reset_index(),
    )

# ================================
# ML FILTER FUNCTION
# ================================
def xgb_gpu_batch_predict(model, X, feature_names,batch_size=100_000, threshold=0.5):
    """
    对大规模数据进行 XGBoost GPU 批量推理
    """
    n_samples = X.shape[0]
    y_pred_list = []

    for i in range(0, n_samples, batch_size):
        batch_X = X.iloc[i:i+batch_size] if hasattr(X, "iloc") else X[i:i+batch_size]
        dmat = xgb.DMatrix(batch_X,feature_names=feature_names)  # 不使用 device 参数

        # XGBClassifier 或 Booster
        if isinstance(model, xgb.XGBClassifier):
            booster = model.get_booster()
            batch_pred_prob = booster.predict(dmat)
        else:
            batch_pred_prob = model.predict(dmat)

        batch_pred = (batch_pred_prob > threshold).astype(np.int32)
        y_pred_list.append(batch_pred)

    return np.concatenate(y_pred_list)


# ====================================
# FAST BUILD CANDIDATES
# ====================================

def build_candidates_with_model(model, doublets_df, hits_df, threshold, batch_size):
    """
    MLP + sklearn Pipeline inference
    """

    # -------------------------------------------------
    # 1) merge hit coordinates
    # -------------------------------------------------
    hits_start = hits_df.rename(columns={
        'hit_id': 'start',
        'x': 'start_x',
        'y': 'start_y',
        'z': 'start_z'
    })

    hits_end = hits_df.rename(columns={
        'hit_id': 'end',
        'x': 'end_x',
        'y': 'end_y',
        'z': 'end_z'
    })

    doublets_df = doublets_df.merge(
        hits_start[['start','start_x','start_y','start_z']],
        on='start', how='left'
    )
    doublets_df = doublets_df.merge(
        hits_end[['end','end_x','end_y','end_z']],
        on='end', how='left'
    )

    doublets_df.dropna(
        subset=['start_x','start_y','start_z','end_x','end_y','end_z'],
        inplace=True
    )

    # -------------------------------------------------
    # 2) feature construction (numpy)
    # -------------------------------------------------
    sx = doublets_df['start_x'].values
    sy = doublets_df['start_y'].values
    sz = doublets_df['start_z'].values
    ex = doublets_df['end_x'].values
    ey = doublets_df['end_y'].values
    ez = doublets_df['end_z'].values

    dx = ex - sx
    dy = ey - sy
    dz = ez - sz

    r1 = np.sqrt(sx*sx + sy*sy)
    r2 = np.sqrt(ex*ex + ey*ey)

    drz = dz / (r2 - r1 + 1e-6)
    dphi = np.arctan2(ey, ex) - np.arctan2(sy, sx)
    dtheta = np.arctan2(r2, ez) - np.arctan2(r1, sz)

    distance = np.sqrt(dx*dx + dy*dy + dz*dz)
    length_ratio = r2 / (r1 + 1e-6)

    # -------------------------------------------------
    # 3) DataFrame + feature names（非常重要）
    # -------------------------------------------------
    X_df = pd.DataFrame({
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "r1": r1,
        "r2": r2,
        "drz": drz,
        "dphi": dphi,
        "dtheta": dtheta,
        "distance": distance,
        "length_ratio": length_ratio
    })

    # -------------------------------------------------
    # 4) MLP / Pipeline inference（自动 StandardScaler）
    # -------------------------------------------------
    t1 = time.time()

    # predict_proba: shape = (N, 2)
    y_prob = model.predict_proba(X_df)[:, 1]
    y_pred = (y_prob > threshold).astype(np.int32)

    t2 = time.time()
    print(f"MLP predict takes {t2 - t1:.2f}s")

    # -------------------------------------------------
    # 5) filter doublets
    # -------------------------------------------------
    mask = (y_pred == 1)
    candidate_doublets = doublets_df.loc[mask, ['start', 'end']].reset_index(drop=True)

    print(f"✅ Selected {len(candidate_doublets)} candidate doublets (threshold={threshold})")
    return candidate_doublets



def run_one(
    event,
    ds,
    model,
    dump_qubo=False,
    plot_tracks=False,
    plot_fake_tracks=False,
):
    hits_path = os.path.join(trackml_path, f'event{event:09d}')

    # --------------------------------------------------
    # Step 1: dataset
    # --------------------------------------------------
    t0 = time.time()
    hits_df, truth_df, particles_df = create_dataset_light(
        hits_path,
        density=ds / 100,
        random_seed=20251010,
        double_hits_ok=False,
        cut_double_hits=False,
        save_dataset=False,
    )
    t1 = time.time()

    # --------------------------------------------------
    # Step 2: doublets
    # --------------------------------------------------
    doublets_df = generate_doublets(hits=hits_df)
    t2 = time.time()

    dw = DataWrapper.from_dataframes(hits_df, truth_df)
    model_q = QallseD0(dw)

    # --------------------------------------------------
    # Step 3: ML filtering
    # --------------------------------------------------
    if model:
        candidate_doublets = build_candidates_with_model(
            model, doublets_df, hits_df, threshold, batch_size
        )
        t3 = time.time()
        model_q.build_model(candidate_doublets)
    else:
        t3 = time.time()
        model_q.build_model(doublets_df)

    # --------------------------------------------------
    # Step 4: build QUBO
    # --------------------------------------------------
    Q = model_q.to_qubo()

    if dump_qubo:
        prefix = f'evt{event}-ds{ds}-'
        with open(path_join(output_path, prefix + 'qubo.pickle'), 'wb') as f:
            pickle.dump(Q, f)

    t4 = time.time()

    # ==================================================
    # Step 5: Solve QUBO with **BSB（你给的那套）**
    # ==================================================

    # ---------- index remap ----------
    index_mapping = {}
    inv_mapping = {}
    custom_index = 0
    for (i, j) in Q.keys():
        for idx in (i, j):
            if idx not in index_mapping:
                index_mapping[idx] = custom_index
                inv_mapping[custom_index] = idx
                custom_index += 1

    # ---------- build QUBO matrix ----------
    row, col, data = [], [], []
    vector = np.zeros(custom_index)

    for (i, j), value in Q.items():
        ii = index_mapping[i]
        jj = index_mapping[j]
        if ii == jj:
            vector[ii] = value
        else:
            row.append(ii)
            col.append(jj)
            data.append(value)

    matrix_ori = coo_array(
        (np.array(data), (np.array(row), np.array(col))),
        shape=(custom_index, custom_index),
    )
    matrix = (matrix_ori + matrix_ori.T) / 2

    # ---------- QUBO -> Ising（保持与你脚本一致） ----------
    J = matrix / 4
    h = vector / 2 + matrix.sum(axis=0) / 2
    J = 2 * J
    h = h[:, np.newaxis]

    scale_factor = np.max([np.abs(J).max(), np.abs(h).max()])
    J = csr_matrix(J / scale_factor)
    h = h / scale_factor

    # ---------- run BSB ----------
    solver = BSB(
        -J,
        h=-h,
        xi=0.55,
        n_iter=300,
        batch_size=10,
        dt=1,
    )
    solver.update()

    # ---------- pick best sample ----------
    sample = np.sign(solver.x)
    sample = (sample + 1) / 2

    energy = (matrix_ori @ sample * sample).sum(axis=0) + vector @ sample
    opt_index = np.argmin(energy)
    opt_energy = energy[opt_index]
    opt_sample = sample[:, opt_index]

    # ---------- rebuild response (Qallse index) ----------
    response = {
        inv_mapping[i]: int(opt_sample[i])
        for i in range(len(opt_sample))
    }

    t5 = time.time()

    # --------------------------------------------------
    # Step 6: Post-processing
    # --------------------------------------------------
    final_doublets, final_tracks = process_response_dict(model_q, response)

    if plot_tracks:
        plotting.iplot_results_tracks(dw, final_tracks, dims=["x", "y", "z"])
    if plot_fake_tracks:
        plotting.iplot_fake_results_tracks(dw, final_tracks)

    p, r, missing = dw.compute_score(final_doublets)
    trackml, track_purity, track_precision, prefect_ratio, real_ratio = (
        dw.compute_trackml_score(final_tracks, cut_layer=False)
    )

    print("BSB QUBO energy =", opt_energy)

    return {
        "event": event,
        "ds": ds,
        "dataset_time": round(t1 - t0, 2),
        "doublets_time": round(t2 - t1, 2),
        "ml_time": round(t3 - t2, 2),
        "qubo_time": round(t4 - t3, 2),
        "solve_time": round(t5 - t4, 2),
        "miss": len(missing),
        "doublets_precision": p,
        "doublets_recall": r,
        "trackml": trackml,
        "n_final_tracks": len(final_tracks),
        "track_precision": track_precision,
        "track_purity": track_purity,
        "prefect_ratio": prefect_ratio,
        "real_ratio": real_ratio,
        "en": float(opt_energy),
    }



# ====================================
# MAIN
# ====================================

if __name__ == "__main__":
    init_logging(logging.INFO, sys.stdout)
    print("loading ML model...")
    model = joblib.load(model_path)

    results = []

    for event in events:
        for ds in dss:
            print(f"\n===> EVENT {event}, DS {ds}")
            report = run_one(event, ds, model=model,dump_qubo=True,plot_tracks = False,plot_fake_tracks=False)
            results.append(report)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_path, "qubo_end2end_statstmpbsb.csv"), index=False)

    print("\n✅ end2end pipeline finished. stats saved!")
