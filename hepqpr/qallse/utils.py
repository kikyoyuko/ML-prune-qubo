import math
from typing import Union

import numpy as np
import pandas as pd

from .type_alias import *


# ==========================
# data loading
# ==========================


def load_hits(path: str) -> pd.DataFrame:
    """
    Load hits from a csv file, set the index to the `hit_id` and compute the `r` (radius) column.
    :param path: the path to the file (the suffix `-hits.csv` is optional). Example: `/path/to/dir/event000001000`
    :return: the dataframe of hits
    """
    if not path.endswith('.csv'): path = f'{path}-hits.csv'
    hits = pd.read_csv(path).set_index('hit_id', drop=False)
    hits.index.rename('idx', inplace=True)
    hits['r'] = np.linalg.norm(hits[['x', 'y']].values.T, axis=0)
    return hits


def load_truth(path: str, hits: pd.DataFrame = None) -> Union[pd.DataFrame, Tuple[pd.DataFrame, List]]:
    """
    Load truth from a csv file, set the index to the `hit_id` and optionally reconstruct the real tracks.
    :param path: the path to the file (the suffix `-truth.csv` is optional). Example: `/path/to/dir/event000001000`
    :param hits: if set, the real tracks are computed and returned as well
    :return: either a dataframe,
        or a dataframe and a list of tracks (represented as a list of hit ids ordered by radius, ascending)
    """
    if not path.endswith('.csv'): path = f'{path}-truth.csv'
    truth = pd.read_csv(path).set_index('hit_id', drop=False)
    truth.index.rename('idx', inplace=True)
    if hits is not None:
        return truth, recreate_tracks(hits, truth)
    else:
        return truth


# ==========================
# segments/tracks conversion
# ==========================

def track_to_xplets(track: TXplet, x=2) -> List[TXplet]:
    """
    Convert a track to a list of xplets. precondition: x <= length of the track.
    :param x: the size of the resulting xplets. Default to 2 (doublet)
    :return: a list of xplets of size x
    """
    return [track[n:n + x] for n in range(len(track) - x + 1)]


def tracks_to_xplets(tracks: List[TXplet], x=2) -> List[TXplet]:
    """Convert a list of tracks to a list of xplets (flattened). """
    return [track[n:n + x] for track in tracks for n in range(len(track) - x + 1)]


def recreate_tracks(hits: pd.DataFrame, df: pd.DataFrame) -> List[TXplet]:
    """
    Recreate tracks from the truth.

    :param hits: the dataframe of hits
    :param df: a dataframe indexed by hit_id with the column `particle_id`
    :return: a list of tracks, each track encoded as a list of hit_id ordered by increasing radius
    """
    tracks = []
    if 'r' not in hits: hits['r'] = np.linalg.norm(hits[['x', 'y']].values.T)
    for particle_id, df in df.groupby('particle_id'):
        if particle_id == 0: continue
        track = hits.loc[df.hit_id.values].sort_values('r').hit_id.values
        tracks.append(track)
    return tracks


def truth_to_xplets(hits, df, x=2) -> List[TXplet]:
    """
    Generate the list of real xplets from the truth.
    :param hits: the dataframe of hits
    :param df: a dataframe indexed by hit_id with the column `particle_id`
    :return: a list of xplets. xplets are encoded as a list of hit_id ordered by increasing radius.
    """
    return tracks_to_xplets(recreate_tracks(hits, df), x=x)


# ==========================
# math
# ==========================

def angle_between(v1, v2):
    """Compute the angle between two vectors."""
    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2 / np.linalg.norm(v2)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))

from numba import njit

@njit
def angle_diff(angle1, angle2):
    """Compute the absolute difference between to angles in radiant. The result is between [0, π]. """
    delta_angle = abs(angle2 - angle1)
    return min(delta_angle, 2 * math.pi - delta_angle)


def curvature(p0, p1, p2):
    """Compute the `Menger curvature <https://en.wikipedia.org/wiki/Menger_curvature>`_ between three
    3D points. """
    # cf. Menger: curvature = 1/R = 4*triangleArea/(sideLength1*sideLength2*sideLength3)
    # Adapted from https://stackoverflow.com/questions/41144224/calculate-curvature-for-3-points-x-y
    (x0, y0), (x1, y1), (x2, y2) = (p0, p1, p2)
    dx1, dy1 = x1 - x0, y1 - y0
    dx2, dy2 = x2 - x0, y2 - y0
    twice_area = dx1 * dy2 - dy1 * dx2
    len0 = math.hypot(dx1, dy1)  # p0.distance(p1);
    len1 = math.hypot(x2 - x1, y2 - y1)  # len1 = p1.distance(p2);
    len2 = math.hypot(dx2, dy2)  # p2.distance(p0);
    return 2 * twice_area / (len0 * len1 * len2)

def cos_angle_between(p0, p1, p2):
    """
    返回角 p0-p1-p2 的余弦值，越接近 1 越直。
    """
    import numpy as np

    v1 = np.array(p0) - np.array(p1)
    v2 = np.array(p2) - np.array(p1)
    dot = np.dot(v1, v2)
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm_product == 0:
        return 1.0  # 避免除零
    return dot / norm_product


@njit
def batch_menger_curvature(xs0, ys0, xs1, ys1, xs2, ys2):
    n = len(xs0)
    curvatures = np.empty(n)
    for i in range(n):
        dx1 = xs1[i] - xs0[i]
        dy1 = ys1[i] - ys0[i]
        dx2 = xs2[i] - xs0[i]
        dy2 = ys2[i] - ys0[i]
        twice_area = dx1 * dy2 - dy1 * dx2

        len0 = (dx1 ** 2 + dy1 ** 2) ** 0.5
        len1 = ((xs2[i] - xs1[i]) ** 2 + (ys2[i] - ys1[i]) ** 2) ** 0.5
        len2 = (dx2 ** 2 + dy2 ** 2) ** 0.5

        denom = len0 * len1 * len2
        if denom != 0:
            curvatures[i] = 2 * twice_area / denom
        else:
            curvatures[i] = 0.0
    return curvatures


@njit
def batch_compute_strength(
    delta_curvs, max_drzs, volayer_spans
):
    tplet_max_drz = 0.1
    qplet_max_dcurv = 1E-4
    num_multiplier = -1
    xy_relative_strength = 0.5
    #xy_power = 1
    #rz_power = 1
    volayer_power = 2
    n = len(delta_curvs)
    strengths = np.empty(n, dtype=np.float32)

    for i in range(n):
        # X-Y curvature difference strength
        #xy_strength = 1.0 - (delta_curvs[i] / qplet_max_dcurv) ** xy_power
        xy_strength = 1.0 - (delta_curvs[i] / qplet_max_dcurv)

        # R-Z angle strength
        #rz_strength = 1.0 - (max_drzs[i] / tplet_max_drz) ** rz_power
        rz_strength = 1.0 - (max_drzs[i] / tplet_max_drz)

        # Weighted numerator
        numerator = num_multiplier * (
            xy_relative_strength * xy_strength +
            (1.0 - xy_relative_strength) * rz_strength
        )

        # Layer span penalty
        #exceed = volayer_spans[i] - hit_counts[i] + 1
        #exceed = volayer_spans[i] - 3
        denominator = (volayer_spans[i] - 2) ** volayer_power

        strength = numerator / denominator

        strengths[i] = strength

    return strengths


def define_circle(p1, p2, p3):
    """
    Returns the center and radius of the circle passing the given 3 points.
    In case the 3 points form a line, returns (None, infinity).

    Taken from: https://stackoverflow.com/a/50974391
    """
    temp = p2[0] * p2[0] + p2[1] * p2[1]
    bc = (p1[0] * p1[0] + p1[1] * p1[1] - temp) / 2
    cd = (temp - p3[0] * p3[0] - p3[1] * p3[1]) / 2
    det = (p1[0] - p2[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p2[1])

    if abs(det) < 1.0e-6:
        # TODO: this is probably not smart as it would crash the code downstream.
        # if the points are aligned, compute the distance between the line
        # and the origin instead
        return (None, np.inf)

    # Center of circle
    cx = (bc * (p2[1] - p3[1]) - cd * (p1[1] - p2[1])) / det
    cy = ((p1[0] - p2[0]) * cd - (p2[0] - p3[0]) * bc) / det

    radius = np.sqrt((cx - p1[0]) ** 2 + (cy - p1[1]) ** 2)
    return ((cx, cy), radius)


# ==========================
# pandas/numpy utils
# ==========================

def intersect_rows(a, b):
    """Return the intersection between a and b, row-wise."""
    if isinstance(a, np.ndarray): a = a.tolist()
    if isinstance(b, np.ndarray): b = b.tolist()
    # return rows that are common to one another
    tmp = np.array(a + b)
    res, cnts = np.unique(tmp, return_counts=True, axis=0)
    return res[cnts > 1]


def diff_rows(a, b):
    """
    Compute both intersection and difference between a and b. A and b must be matrices with the same number of
    columns.
    :param a: an matrix-like object
    :param b: another matrix-like object with the same number of columns as a
    :return: three matrices, as a python List of List:
        * rows only in a,
        * rows only in b,
        * rows in a and b
    """
    if isinstance(a, np.ndarray): a = a.tolist()
    if isinstance(b, np.ndarray): b = b.tolist()
    # return rows that are common to one another
    tmp = np.array(a + b)
    res, idx, cnt = np.unique(tmp, return_counts=True, return_index=True, axis=0)
    return (
        res[(cnt == 1) & (idx < len(a)), :].tolist(),  # only in a
        res[(cnt == 1) & (idx >= len(a)), :].tolist(),  # only in b
        res[cnt > 1].tolist()  # in a and b
    )


def pd_read_csv_array(csv_rows: List[str], **kwargs):
    """Create a pandas dataframe from a list of rows in csv format. The first row is the header. Additional parameters
    will be passed to `pd.read_csv`."""
    import pandas as pd
    # create a pseudo-file with the results as CSV
    from io import StringIO
    csv = StringIO()
    csv.write('\n'.join(csv_rows))
    csv.seek(0)
    # get the results into a pandas dataframe
    return pd.read_csv(csv, **kwargs)


# ==========================
# other
# ==========================

def merge_dicts(default, overrides):
    """
    Merge ``override`` into ``default`` recursively.
    As the names suggest, if an entry is defined in both, the value in ``overrides`` takes precedence.
    """
    import collections
    for k, v in overrides.items():
        if isinstance(v, collections.Mapping):
            default[k] = merge_dicts(default.get(k, {}), v)
        else:
            default[k] = v
    return default


def transform_qubo(Q, bias_weight, conflict_strength, bw_marker=10, cs_marker=20):
    Q2 = dict()
    for k, v in Q.items():
        if v == bw_marker:
            Q2[k] = bias_weight
        elif v == cs_marker:
            Q2[k] = conflict_strength
        else:
            Q2[k] = v
    return Q2
