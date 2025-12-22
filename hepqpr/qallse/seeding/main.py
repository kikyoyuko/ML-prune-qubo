import os
import re
import matplotlib.pyplot as plt
import click

from .config import *
from .doublet_making import *
from .storage import *
from .topology import DetectorModel
import time

def generate_doublets(*args, **kwargs) -> pd.DataFrame:
    seeding_results = run_seeding(*args, **kwargs)
    doublets = structures_to_doublets_outer_only(*seeding_results)
    doublets_df = pd.DataFrame(doublets, columns=['start', 'end']).drop_duplicates()
    print(f"✅ Generated {len(doublets_df)} candidate doublets")
    return doublets_df

def visualize_binZ(spStorage, constants):
    """
    Visualize zBin distribution for each detector layer.
    """
    nLayers = constants.nLayers

    for L in range(nLayers):
        mask = (spStorage.layerID == L)
        if not mask.any():
            continue

        zBins = spStorage.zBin[mask]
        zVals = spStorage.z[mask]

        nbins = spStorage.zBinsPerLayer[L]
        zmin = spStorage.zMinPerLayer[L]

        print(f"\nLayer {L}:")
        print(f"  z range: [{zVals.min():.1f}, {zVals.max():.1f}]")
        print(f"  BIN count = {nbins}")
        print(f"  zBin range = [{zBins.min()}, {zBins.max()}]")

        # --- histogram of zBin ---
        plt.figure(figsize=(10,4))
        plt.hist(zBins, bins=np.arange(nbins+1)-0.5)
        plt.title(f"Layer {L} — zBin distribution")
        plt.xlabel("zBin index")
        plt.ylabel("Counts")
        plt.grid(alpha=0.3)
        plt.show()

        # --- z vs zBin scatter ---
        plt.figure(figsize=(10,4))
        plt.scatter(zVals, zBins, s=2)
        plt.title(f"Layer {L} — (z vs zBin)")
        plt.xlabel("z coordinate")
        plt.ylabel("zBin")
        plt.grid(alpha=0.3)
        plt.show()

def build_z_slice_maps(config, spStorage):
    """
    Compute z-bin indices for each hit, supporting double zSliceWidth:
    - zBinIn  : for doublets where this layer is the inner layer
    - zBinOut : for doublets where this layer is the outer layer
    """

    N = len(spStorage.z)
    spStorage.zBinIn = np.zeros(N, dtype=np.int32)
    spStorage.zBinOut = np.zeros(N, dtype=np.int32)

    spStorage.zBinsPerLayerIn = [0] * config.nLayers
    spStorage.zBinsPerLayerOut = [0] * config.nLayers
    spStorage.zMinPerLayer = [0] * config.nLayers

    # rebuild layer index for each hit
    spStorage.layerID = np.zeros(N, dtype=np.int32)
    for sliceIdx in range(config.nPhiSlices):
        slr = spStorage.phiSlices[sliceIdx]
        for L in range(config.nLayers):
            b = slr.layerBegin[L]
            e = slr.layerEnd[L]
            if e > b:
                spStorage.layerID[b:e] = L

    for L in range(config.nLayers):
        if L < 4:
            zmin, zmax = -500, 500
        else:
            zmin, zmax = -1100, 1100
        spStorage.zMinPerLayer[L] = zmin

        dz_in  = config.zSliceWidth_in.get(L, 300)
        dz_out = config.zSliceWidth_out.get(L, 300)

        nbins_in  = int(np.ceil((zmax - zmin) / dz_in))
        nbins_out = int(np.ceil((zmax - zmin) / dz_out))

        spStorage.zBinsPerLayerIn[L]  = nbins_in
        spStorage.zBinsPerLayerOut[L] = nbins_out

        mask = (spStorage.layerID == L)
        if mask.any():
            spStorage.zBinIn[mask]  = np.floor((spStorage.z[mask] - zmin) / dz_in).astype(np.int32)
            spStorage.zBinOut[mask] = np.floor((spStorage.z[mask] - zmin) / dz_out).astype(np.int32)

    # ⚠️ 为兼容 doublet_making_last
    spStorage.zBinsPerLayer = spStorage.zBinsPerLayerOut


def build_phi_z_grid(constants, spStorage):
    """
    Build 2D φ–z grids for every layer.
    gridIn[layer][phi][z]  = hit indices (when layer is INNER)
    gridOut[layer][phi][z] = hit indices (when layer is OUTER)
    """

    nPhi = constants.nPhiSlices
    nLayers = constants.nLayers

    spStorage.gridIn  = [[[] for _ in range(nPhi)] for _ in range(nLayers)]
    spStorage.gridOut = [[[] for _ in range(nPhi)] for _ in range(nLayers)]

    # Now fill the 2D grid
    zBinIn  = spStorage.zBinIn
    zBinOut = spStorage.zBinOut
    phiBin  = spStorage.phiBin
    layer   = spStorage.layerID

    for i in range(len(spStorage.z)):
        L = layer[i]
        p = phiBin[i]

        zi = zBinIn[i]
        zo = zBinOut[i]

        # Append to gridIn
        gridInLayer = spStorage.gridIn[L]
        # Ensure enough z-bins
        while len(gridInLayer[p]) <= zi:
            gridInLayer[p].append([])
        gridInLayer[p][zi].append(i)

        # Append to gridOut
        gridOutLayer = spStorage.gridOut[L]
        while len(gridOutLayer[p]) <= zo:
            gridOutLayer[p].append([])
        gridOutLayer[p][zo].append(i)

def run_seeding(hits_path=None, hits=None, config_cls=HptSeedingConfig):
    det = DetectorModel.buildModel_TrackML()
    n_layers = len(det.layers)
    hits = pd.read_csv(hits_path, index_col=False) if hits is None else hits.copy()
    config = config_cls(n_layers)

    spStorage = SpacepointStorage(hits, config)
    # 1) 计算 zBinIn / zBinOut
    #build_z_slice_maps(config, spStorage)

    # 2) 构建 2D grid（phi × z bin）
    #build_phi_z_grid(config, spStorage)
    doubletsStorage = DoubletStorage()
    #doublet_making_layer2(config, spStorage, det, doubletsStorage)
    doublet_making_vectorized_outer_only(config, spStorage, det, doubletsStorage)
    return hits, spStorage, doubletsStorage

def structures_to_doublets(hits: pd.DataFrame = None, sps: SpacepointStorage = None, ds: DoubletStorage = None):
    # 转成 numpy 数组（如果不是）
    spmIdx = np.asarray(ds.spmIdx)
    inner = np.asarray(ds.inner)
    outer = np.asarray(ds.outer)
    innerStart = np.asarray(ds.innerStart)
    outerStart = np.asarray(ds.outerStart)

    # 生成 inner 连接的起点和终点索引
    inner_repeat = np.repeat(spmIdx, np.diff(np.append(innerStart, len(inner))))
    start_idx_inner = inner
    end_idx_inner = inner_repeat

    # outer 同理
    outer_repeat = np.repeat(spmIdx, np.diff(np.append(outerStart, len(outer))))
    start_idx_outer = outer_repeat
    end_idx_outer = outer

    # 拼接成统一数组
    start_idx = np.concatenate([start_idx_inner, start_idx_outer])
    end_idx = np.concatenate([end_idx_inner, end_idx_outer])

    # 映射回 hit_id
    start_hits = sps.idsp[start_idx]
    end_hits = sps.idsp[end_idx]

    return np.stack([start_hits, end_hits], axis=1)

def structures_to_doublets_outer_only(hits: pd.DataFrame = None,
                                      sps=None,
                                      ds=None):
    """
    Converts DoubletStorage (outer-only) to array of (start_hit_id, end_hit_id).
    Compatible with vectorized outer-only doublet maker.
    """

    # 转成 numpy 数组（确保类型一致）
    spmIdx = np.asarray(ds.spmIdx)
    outer = np.asarray(ds.outer)
    outerStart = np.asarray(ds.outerStart)

    # 计算每个 spm 的 doublet 数量
    outer_counts = np.diff(np.append(outerStart, len(outer)))

    # 为每个 outer hit 重复其所属的 spm index
    outer_repeat = np.repeat(spmIdx, outer_counts)

    # 起点为 spmIdx，对应 doublet 起点；终点为 outer
    start_idx = outer_repeat
    end_idx = outer

    # 映射回 hit_id
    start_hits = sps.idsp[start_idx]
    end_hits = sps.idsp[end_idx]

    # 拼接成 N×2 矩阵
    return np.stack([start_hits, end_hits], axis=1)

@click.command(context_settings=dict(help_option_names=['-h', '--help']))
@click.option('-o', '--out', default=None)
@click.option('--score/--no-score', is_flag=True, default=True)
@click.argument('hits_path', default='/tmp/barrel_100/event000001000')
def cli(out=None, score=True, hits_path=None):
    '''
    Generate initial doublets.
    '''
    path = hits_path.replace('-hits.csv', '')
    event_id = re.search('(event[0-9]+)', hits_path)[0]
    if out is None: out = os.path.dirname(hits_path)

    print(f'Loading file {hits_path}')
    hits = pd.read_csv(path + '-hits.csv').set_index('hit_id', drop=False)

    doublets_df = generate_doublets(hits=hits)
    print(f'found {doublets_df.shape[0]} doublets.')

    if score:
        from hepqpr.qallse.data_wrapper import DataWrapper
        dw = DataWrapper.from_path(path)
        p, r, ms = dw.compute_score(doublets_df.values)
        print(f'DBLETS SCORE -- precision {p * 100}%, recall: {r * 100}% (missing doublets: {len(ms)})')

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f'{event_id}-doublets.csv'), 'w') as f:
        doublets_df.to_csv(f, index=False)
        print(f'doublets written to {f.name}')

    print('done')
