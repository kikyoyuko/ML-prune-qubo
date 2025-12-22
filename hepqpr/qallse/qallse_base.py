import itertools
import logging
import sys
import time
from abc import ABC, abstractmethod
from typing import Union

import pandas as pd
from dwave_qbsolv import QBSolv
from .other.stdout_redirect import capture_stdout

from .data_structures import *
from .data_wrapper import DataWrapper
from .utils import tracks_to_xplets,batch_menger_curvature,angle_diff,batch_compute_strength,curvature
from joblib import Parallel, delayed
from time import process_time




class ConfigBase(ABC):
    """Encapsulate parameters for a model. The parameters can be defined as class attributes."""

    def as_dict(self):
        """Return the current configuration as a dictionary."""
        return dict([(k, getattr(self, k)) for k in dir(self)
                     if not k.startswith('_') and not k in ['as_dict', 'update']])

    def update(self, logger=None, **kwargs):
        """Update this configuration, doing type conversions if necessary."""
        for k, v in kwargs.items():
            try:
                if hasattr(self, k):
                    typ = type(getattr(self, k))
                    if type(v) != typ: v = typ(v)
                    setattr(self, k, v)
                else:
                    logger.warning(f'got an unknown config parameter {k}={v}')
            except Exception:
                if logger is not None:
                    logger.warning(f'ignored config {k}={v}, wrong type (should be of {typ})')


# ============================================================

class QallseBase(ABC):
    """Abstract base class of a Qallse model. Handles everything except the hard cuts and the qubo weights computations."""

    def __init__(self, dataw: DataWrapper, **config):
        """Initialise a model with the given dataset. All other parameters will override the default configuration."""

        self.logger = logging.getLogger(self.__module__)
        self.dataw = dataw

        self.config = self._get_base_config()
        self.config.update(logger=self.logger, **config)
        self.logger.debug(f'using config:')
        for (k, v) in self.config.as_dict().items(): self.logger.debug(f'    {k}: {v}')

        #: All hits generated
        self.hits: Dict[str, Hit] = {}
        #: All doublets generated
        self.doublets: List[Doublet] = []
        #: All triplets generated
        self.triplets: List[Triplet] = []
        #: All quadruplets generated
        self.quadruplets: List[Quadruplet] = []

        self.quadruplets0: List[Quadruplet] = []
        #: Triplets that will figure in the QUBO as variables
        self.qubo_triplets: Set[Triplet] = set()
        #: Doublets used by at least one triplet included in the QUBO
        self.qubo_doublets: Set[Doublet] = set()
        #: Hits used by at least one Xplet in the QUBO
        self.qubo_hits: Dict[str, Hit] = {}

        for row in self.dataw.hits.iterrows():
            h = Hit(**dict(row[1]))
            self.hits[h.hit_id] = h

    @abstractmethod
    def _get_base_config(self):
        # [ABSTRACT] Return an instance of a subclass of `ConfigBase` holding all model parameters
        pass
    

    def build_model(self, doublets: Union[pd.DataFrame, List, np.array]):
        """
        Do the preprocessing, i.e. prepare everything so the QUBO can be generated.
        This includes creating the structures (hits, doublets, triplets, quadruplets) and computing the weights.

        :param doublets: the input doublets
        :return: self (for chaining)
        """
        start_time = time.process_time()
        self.hard_cuts_stats = self.hard_cuts_stats[:1]

        initial_doublets = doublets.values if isinstance(doublets, pd.DataFrame) else doublets

        self._create_doublets(initial_doublets)
        self._create_tps()
        self._create_quadruplets()
        
        end_time = time.process_time() - start_time

        self.logger.info(
            f'Model built in {end_time:.2f}s. '
            f'doublets: {len(self.doublets)}/{len(self.qubo_doublets)}, '
            f'triplets: {len(self.triplets)}/{len(self.qubo_triplets)}, '
            f'quadruplets: {len(self.quadruplets)}')

        return self

    def sample_qubo(self, Q: TQubo = None, return_time=False, logfile: str = None, seed: int=None, **qbsolv_params) -> Union[
        object, Tuple[object, float]]:
        """
        Submit a QUBO to (see `qbsolv <https://github.com/dwavesystems/qbsolv>`_).

        :param Q: the QUBO. If not defined, :py:meth:~`to_qubo` will be called.
        :param return_time: if set, also return the execution time (in seconds)
        :param qbsolv_params: parameters to pass to qbsolv's `sample_qubo` method
        :param logfile: path to a file. if set, all qbsolv output will be redirected to this file
        :param seed: the random seed for qbsolv. **MUST** be a 32-bits integer with entropy !
        :return: a dimod response or a tuple (dimod response, exec_time)
         (see `dimod.Response <https://docs.ocean.dwavesys.com/projects/dimod/en/latest/reference/response.html>`_)
        """
        if Q is None: Q = self.to_qubo()
        if seed is None:
            import random
            seed = random.randint(0, 1<<31)

        # run qbsolv
        start_time = time.process_time()
        try:
            with capture_stdout(logfile):
                response = QBSolv().sample_qubo(Q, seed=seed, **qbsolv_params)
        except: # fails if called from ipython notebook...
            response = QBSolv().sample_qubo(Q, seed=seed, **qbsolv_params)

        exec_time = time.process_time() - start_time

        self.logger.info(f'QUBO of size {len(Q)} sampled in {exec_time:.2f}s (seed {seed}).')

        return (response, exec_time) if return_time else response

    @classmethod
    def process_sample(self, sample: TDimodSample) -> List[TXplet]:
        """
        Convert a QUBO solution into a set of doublets.
        The sample needs to behave like a dictionary, but can also be an instance of dimod.SampleView.

        :param sample: the QUBO response to process
        :return: the list of final doublets
        """
        final_triplets = [Triplet.name_to_hit_ids(k) for k, v in sample.items() if v == 1]
        final_doublets = tracks_to_xplets(final_triplets)
        return np.unique(final_doublets, axis=0).tolist()

    # ---------------------------------------------

    def _create_doublets(self, initial_doublets):
        start_time = process_time()
        initial_doublets = self._filter_valid_doublet_pairs(initial_doublets)
        doublets = []
        
        for start_id, end_id in initial_doublets:
            start, end = self.hits[start_id], self.hits[end_id]
            d = Doublet(start, end)
            start.outer.append(d)
            end.inner.append(d)
            doublets.append(d)

        self.doublets = doublets
        self.logger.info(f'Created {len(doublets)} doublets.')
        self.logger.info(f'Doublet creation took {process_time() - start_time:.2f}s')

    def _create_doublets0(self, initial_doublets):
        start_time = time.process_time()
        # Generate Doublet structures from the initial doublets, calling _is_invalid_doublet to apply early cuts
        doublets = []
        for (start_id, end_id) in initial_doublets:
            start, end = self.hits[start_id], self.hits[end_id]
            d = Doublet(start, end)
            if not self._is_invalid_doublet(d):
                start.outer.append(d)
                end.inner.append(d)
                doublets.append(d)
        self.logger.info(f'created {len(doublets)} doublets.')
        self.doublets = doublets
        take_time = time.process_time() - start_time
        self.logger.info(f'created doublets take {take_time:.2f}s')

    @abstractmethod
    def _is_invalid_doublet(self, dblet: Doublet) -> bool:
        # [ABSTRACT] Apply early cuts on doublets, return True if the doublet should be discarded.
        pass

    def _create_triplets(self):
        d1d2_pairs = []
        xs0, ys0, xs1, ys1, xs2, ys2 = [], [], [], [], [], []
        append_xs0=xs0.append
        append_ys0=ys0.append
        append_xs1=xs1.append
        append_ys1=ys1.append
        append_xs2=xs2.append
        append_ys2=ys2.append
        drz_vals = []
        
        start_time = time.process_time()
        for d1 in self.doublets:
            p0 = d1.h1.coord_2d
            p1 = d1.h2.coord_2d
            for d2 in d1.h2.outer:
                # 先简单几何剪枝
                if d2.hits[1].volayer - d1.hits[0].volayer < 4:
                    #rz_angle_diff = angle_diff(d1.rz_angle, d2.rz_angle)
                    rz_angle_diff = abs(d2.rz_angle-d1.rz_angle)
                    if rz_angle_diff < 0.1:
                        # 保存 pair 及其必要信息用于批量计算
                        d1d2_pairs.append((d1, d2))
                        drz_vals.append(rz_angle_diff)
                        p2 = d2.h2.coord_2d
                        append_xs0(p0[0]); append_ys0(p0[1])
                        append_xs1(p1[0]); append_ys1(p1[1])
                        append_xs2(p2[0]); append_ys2(p2[1])

        # 转换为 numpy array 批量计算 curvature
        xs0 = np.array(xs0)
        ys0 = np.array(ys0)
        xs1 = np.array(xs1)
        ys1 = np.array(ys1)
        xs2 = np.array(xs2)
        ys2 = np.array(ys2)
        time0 = time.process_time()
        take_time0 =time0 - start_time
        self.logger.info(f'pre_create t1t2pair take {take_time0:.2f}s')
        
        curvs = batch_menger_curvature(xs0, ys0, xs1, ys1, xs2, ys2)
        take_time1 = time.process_time() - time0
        self.logger.info(f'piliang curvs take {take_time1:.2f}s')

        # 二次筛选 + 创建 Triplet 实例
        start_time = time.process_time()
        triplets = []
        for (d1, d2), curv, drz in zip(d1d2_pairs, curvs, drz_vals):
            if abs(curv) < 8E-4:  # curvature 剪枝
                t = Triplet(d1, d2)
                t.curvature = curv
                t.drz = drz
                triplets.append(t)
                d1.outer.append(t)
                d2.inner.append(t)
                """if self.dataw.is_real_xplet(t.hit_ids()) == XpletType.REAL:
                    real_tp+=1"""
        #print("old len realt",real_tp)
        take_time = time.process_time() - start_time
        self.logger.info(f'two_cut take triplets {take_time:.2f}s')
        self.logger.info(f'start has {len(curvs)} triplets.')
        self.logger.info(f'created {len(triplets)} triplets.')
        self.triplets = triplets
    
    def _create_tps(self):
        doublets = self.doublets
        real_tp  =0
        pairs = []
        drz_list = []
        coords = []
        all_tp = 0
        append_pair = pairs.append
        append_drz = drz_list.append
        append_coords = coords.append

        start_time = time.process_time()

        for d1 in doublets:
            d1_volayer = d1.hits[0].volayer
            d1_rz_angle = d1.rz_angle
            p0 = d1.h1.coord_2d
            p1 = d1.h2.coord_2d

            for d2 in d1.h2.outer:
                all_tp +=1
                #continue
                rz_diff = abs(d2.rz_angle - d1_rz_angle)
                if rz_diff < 0.1 and (d2.hits[1].volayer - d1_volayer < 4):
                    p2 = d2.h2.coord_2d
                    append_pair((d1, d2))
                    append_drz(rz_diff)
                    append_coords((p0, p1, p2))

        time0 = time.process_time()
        self.logger.info(f'pre_create t1t2pair take {time0 - start_time:.2f}s')

        # 转为 NumPy 批量计算
        coords = np.array(coords)
        xs0, ys0 = coords[:, 0, 0], coords[:, 0, 1]
        xs1, ys1 = coords[:, 1, 0], coords[:, 1, 1]
        xs2, ys2 = coords[:, 2, 0], coords[:, 2, 1]

        curvs = batch_menger_curvature(xs0, ys0, xs1, ys1, xs2, ys2)

        time1 = time.process_time()
        self.logger.info(f'piliang curvs take {time1 - time0:.2f}s')

        # 二次筛选：曲率门限
        mask = np.abs(curvs) < 8e-4
        selected_indices = np.where(mask)[0]

        triplets = []
        for i in selected_indices:
            d1, d2 = pairs[i]
            t = Triplet(d1, d2)
            t.curvature = curvs[i]
            t.drz = drz_list[i]
            d1.outer.append(t)
            d2.inner.append(t)
            triplets.append(t)

        self.triplets = triplets

        self.logger.info(f'two_cut take triplets {time.process_time() - time1:.2f}s')
        self.logger.info(f'start has {all_tp} triplets.')
        self.logger.info(f'created {len(triplets)} triplets.')


    @abstractmethod
    def _is_invalid_triplet(self, tplet: Triplet) -> bool:
        # [ABSTRACT] Apply early cuts on triplets, return True if the triplet should be discarded.
        pass

    """def _create_quadruplets(self, register_qubo=True):
        # Generate Quadruplet structures from Triplets, calling _is_invalid_quadruplet to apply early cuts
        # If register_qubo is True, the model will be "cleaned" at the same time, saving one iteration
        # Here, cleaning means registering the quadruplet as used in the qubo (see _register_qubo_quadruplet).
        # Set it to False if you plan to do another pass of filtering on quadruplet (in this case, it is your
        # responsibility to call _register_qubo_quadruplet) or if you want to include all the generated triplet
        # in the QUBO (in this case, you have to set the `qubo_*` structures properly)
        quadruplets = []
        q0=0
        for t1 in self.triplets:
            for t2 in t1.d2.outer:
                q0+=1
                qplet = Quadruplet(t1, t2)
                if not self._is_invalid_quadruplet(qplet):
                    t1.outer.append(qplet)
                    t2.inner.append(qplet)
                    qplet.strength = self._compute_strength(qplet)
                    quadruplets.append(qplet)
                    if register_qubo:
                        self._register_qubo_quadruplet(qplet)
        self.logger.info(f'start {q0} quadruplets.')
        self.logger.info(f'created {len(quadruplets)} quadruplets.')
        self.quadruplets = quadruplets"""

    def _create_quadruplets(self, register_qubo=True):
        # 使用批量 strength 计算和剪枝，避免不必要的 Quadruplet 构造
        real_qp = 0
        t1t2_pairs = []
        delta_curvs = []
        max_drzs = []
        volayer_spans = []
        qplet_max_dcurv = 1E-4  # (vs4E-4)

        append_pair = t1t2_pairs.append
        append_dcurv = delta_curvs.append
        append_drz = max_drzs.append
        append_span = volayer_spans.append
        start_time = time.process_time()
        # Phase 1: 初步筛选，构建候选列表
        for t1 in self.triplets:
            t1_curv = t1.curvature
            t1_drz = t1.drz
            t1_v = t1.hits[0].volayer
            for t2 in t1.d2.outer:
                dcurv = abs(t1_curv - t2.curvature)
                if dcurv < qplet_max_dcurv:
                    max_drz = max(t1_drz, t2.drz)
                    span = t2.hits[-1].volayer - t1_v
                    #hit_count = len(t1.hits) + 1  # t2 添加一个新 hit

                    append_pair((t1, t2))
                    append_dcurv(dcurv)
                    append_drz(max_drz)
                    append_span(span)
                    #hit_counts.append(hit_count)

        # Phase 2: 批量计算 strength
        strengths = batch_compute_strength(
            np.array(delta_curvs),
            np.array(max_drzs),
            np.array(volayer_spans)
        )

        # Phase 3: 根据 strength 和路径剪枝构建 Quadruplet
        quadruplets = []
        qplet_max_strength = -0.2
        for (t1, t2), strength, dcurv, span in zip(t1t2_pairs, strengths, delta_curvs, volayer_spans):
            if strength < qplet_max_strength:
                qplet = Quadruplet(t1, t2)
                qplet.strength = strength
                qplet.delta_curvature = dcurv
                qplet.volayer_span = span
                quadruplets.append(qplet)
                """if self.dataw.is_real_xplet(qplet.hit_ids()) == XpletType.REAL:
                    real_qp+=1"""
                t1.outer.append(qplet)
                t2.inner.append(qplet)

        if register_qubo:
            self._register_qubo_quadruplet(qplet)

        self.quadruplets = quadruplets
        self.logger.info(f'created quadruplets take {time.process_time() - start_time:.2f}s')
        self.logger.info(f'created {len(quadruplets)} quadruplets.')
        self.logger.info(f'has real_qp {real_qp}.')

    @abstractmethod
    def _is_invalid_quadruplet(self, qplet: Quadruplet) -> bool:
        # [ABSTRACT] Apply early cuts on quadruplets, return True if the quadruplet should be discarded.
        pass

    def _register_qubo_quadruplet(self, qplet: Quadruplet):
        # Mark all triplets, doublets and hits used by this quadruplet as "kept", so that they will be used
        # when constructing the QUBO.
        for d in qplet.doublets():
            d.h1.outer_kept.add(d)
            d.h2.inner_kept.add(d)
        for t in [qplet.t1, qplet.t2]:
            t.d1.outer_kept.add(t)
            t.d2.inner_kept.add(t)

        self.qubo_doublets.update(qplet.doublets())
        self.qubo_hits.update(zip(qplet.hit_ids(), qplet.hits))
        self.qubo_triplets.update([qplet.t1, qplet.t2])


    def _register_qubo_quadruplet2(self, qplet: Quadruplet):
        # Mark all triplets, doublets and hits used by this quadruplet as "kept", so that they will be used
        # when constructing the QUBO.
        for d in qplet.doublets():
            d.h1.outer_kept.add(d)
            d.h2.inner_kept.add(d)
        for t in [qplet.t1, qplet.t2]:
            t.d1.outer_kept.add(t)
            t.d2.inner_kept.add(t)

        self.qubo_doublets.update(qplet.doublets())
        self.qubo_hits.update(zip(qplet.hit_ids(), qplet.hits))
        self.qubo_triplets.update([qplet.t1, qplet.t2])

    @abstractmethod
    def _compute_weight(self, tplet: Triplet) -> float:
        # [ABSTRACT] Return the bias weight (linear) that should be associated to this triplet in the QUBO
        pass

    @abstractmethod
    def _compute_strength(self, qplet: Quadruplet) -> float:
        # [ABSTRACT] Return the coupling strength associated to the coupler between `qplet.t1` and `qplet.t2` in the
        # QUBO. This will be called for each quadruplet generated is should in theory be negative to *tie* `t1`
        # and `t2` together (as opposed to _compute_conflict_strength)
        pass

    @abstractmethod
    def _compute_conflict_strength(self, t1: Triplet, t2: Triplet):
        # [ABSTRACT] Return the coupling strength associated to the coupler between `t1` and `t2` in the
        # QUBO. If this method is called, it means that `t1` and `t2` are in conflict: they are both using
        # one or more hits in a conflicting manner and should not both figure in the solution. Hence, we expect
        # the return value to be positive.
        pass

    # ---------------------------------------------

    def to_qubo0(self, return_stats=False) -> Union[TQubo, Tuple[TQubo, Tuple[int, int, int]]]:
        """
        Generate the QUBO. Attention: ensure that :py:meth:~`build_model` has been called previously.
        :param return_stats: if set, also return the number of variables and coulpers.
        :return: either the QUBO, or a tuple (QUBO, (n_vars, n_incl_couplers, n_excl_couplers))
        """

        Q = {}
        hits, doublets, triplets = self.qubo_hits, self.qubo_doublets, self.qubo_triplets
        quadruplets = self.quadruplets

        start_time = time.process_time()
        # 1: qbits with their weight (doublets with a common weight)
        for q in triplets:
            q.weight = self._compute_weight(q)
            Q[(str(q), str(q))] = q.weight
        n_vars = len(Q)

        # 2a: exclusion couplers (no two triplets can share the same doublet)
        for hit_id, hit in hits.items():
            for conflicts in [hit.inner_kept, hit.outer_kept]:
                for (d1, d2) in itertools.combinations(conflicts, 2):
                    for t1 in d1.inner_kept | d1.outer_kept:
                        for t2 in d2.inner_kept | d2.outer_kept:
                            if t1 == t2:
                                self.logger.warning(f'tplet_1 == tplet_2 == {t1}')
                                continue
                            key = (str(t1), str(t2))
                            if key not in Q and tuple(reversed(key)) not in Q:
                                Q[key] = self._compute_conflict_strength(t1, t2)

        n_excl_couplers = len(Q) - n_vars
        # 2b: inclusion couplers (consecutive doublets with a good triplet)
        for q in quadruplets:
            key = (str(q.t1), str(q.t2))
            Q[key] = q.strength

        n_incl_couplers = len(Q) - (n_vars + n_excl_couplers)
        exec_time = time.process_time() - start_time

        self.logger.info(f'Qubo generated in {exec_time:.2f}s. Size: {len(Q)}. Vars: {n_vars}, '
                         f'excl. couplers: {n_excl_couplers}, incl. couplers: {n_incl_couplers}')
        if return_stats:
            return Q, (n_vars, n_incl_couplers, n_excl_couplers)
        else:
            return Q

    def to_qubo(self, return_stats=False):
        """
        Build a QUBO dictionary { (var_i, var_j): weight }
        Optimized version:
        - use integer IDs instead of string
        - normalized tuple ordering for symmetric keys
        - cleaner structure
        """

        Q = {}

        # Local references (avoid repeated attribute lookups)
        hits = self.qubo_hits
        triplets = self.qubo_triplets
        quadruplets = self.quadruplets

        # --- 1) BIAS TERMS ----------------------------------------------------
        # Each triplet t gets a self-coupler (t, t) = weight
        start_time = time.process_time()
        for t in triplets:
            w = self._compute_weight(t)
            # using integer ID instead of string repr
            Q[(t.q_index, t.q_index)] = w

        n_vars = len(Q)

        # --- 2) EXCLUSION COUPLERS --------------------------------------------
        # Triplets that share any doublet cannot both be active.
        #
        # Original logic:
        #   for each hit:
        #       for all combinations of conflicting doublets:
        #           for all t1 in d1.inner+outer:
        #               for all t2 in d2.inner+outer:
        #                   if t1!=t2: Q[(t1,t2)] = conflict strength
        #
        # Optimization:
        #   uniformly sort (t1.id, t2.id) so no reversed duplicates
        #

        for hit in hits.values():
            # combine inner_kept & outer_kept
            for conflicts in [hit.inner_kept, hit.outer_kept]:

                # choose doublets pair
                for d1, d2 in itertools.combinations(conflicts, 2):

                    # for each pair of triplets touching these doublets
                    tset1 = d1.inner_kept | d1.outer_kept
                    tset2 = d2.inner_kept | d2.outer_kept

                    for t1 in tset1:
                        for t2 in tset2:
                            if t1 is t2:
                                continue

                            # sorted tuple ensures symmetric key normalization
                            i, j = t1.q_index, t2.q_index
                            if i == j:
                                continue

                            if i < j:
                                key = (i, j)
                            else:
                                key = (j, i)

                            if key not in Q:
                                Q[key] = self._compute_conflict_strength(t1, t2)

        n_excl_couplers = len(Q) - n_vars

        # --- 3) INCLUSION COUPLERS --------------------------------------------
        # Quadruplets encode continuity constraints between two triplets
        #
        # key = (t1.id, t2.id)
        #
        # These **override** exclusion couplers when present.
        #

        for q in quadruplets:
            i, j = q.t1.q_index, q.t2.q_index
            if i < j:
                key = (i, j)
            else:
                key = (j, i)

            Q[key] = q.strength

        n_incl_couplers = len(Q) - (n_vars + n_excl_couplers)

        exec_time = time.process_time() - start_time

        self.logger.info(
            f'QUBO generated in {exec_time:.2f}s. Size={len(Q)}, vars={n_vars}, '
            f'excl={n_excl_couplers}, incl={n_incl_couplers}'
        )

        if return_stats:
            return Q, (n_vars, n_incl_couplers, n_excl_couplers)
        else:
            return Q