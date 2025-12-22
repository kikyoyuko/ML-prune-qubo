import numpy as np
from .storage import *

import numpy as np


def doublet_making(constants, spStorage: SpacepointStorage, detModel, doubletsStorage: DoubletStorage):
    """
    Optimized and vectorized version of DoubletCountingKernelCuda.cuh.
    """
    for sliceIdx in range(constants.nPhiSlices):
        for layerIdx in range(constants.nLayers):
            slr: SpacepointLayerRange = spStorage.phiSlices[sliceIdx]
            spBegin = slr.layerBegin[layerIdx]
            spEnd = slr.layerEnd[layerIdx]

            if spEnd - spBegin == 0:
                continue

            for spmIdx in range(spBegin, spEnd):
                spmZ = spStorage.z[spmIdx]
                spmR = spStorage.r[spmIdx]
                isPixel = spStorage.type[spmIdx]

                inner = []
                outer = []

                for deltaSlice in range(-1, 2):
                    nextSlice = (sliceIdx + deltaSlice) % constants.nPhiSlices
                    next_slr = spStorage.phiSlices[nextSlice]

                    for next_layer in range(constants.nLayers):
                        next_spBegin = next_slr.layerBegin[next_layer]
                        next_spEnd = next_slr.layerEnd[next_layer]
                        if next_spBegin == next_spEnd:
                            continue

                        # same layer & different slice: skip
                        if next_layer == layerIdx and deltaSlice != 0:
                            continue

                        # same layer & same slice: short doublets
                        if next_layer == layerIdx:
                            r_cand = spStorage.r[next_spBegin:next_spEnd]
                            z_cand = spStorage.z[next_spBegin:next_spEnd]

                            delta_r = r_cand - spmR
                            delta_z = z_cand - spmZ
                            theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                            mask_rad = np.abs(delta_r) < 10
                            mask_theta = np.abs(theta) < constants.maxCtg
                            mask = mask_rad & mask_theta

                            candidate_indices = np.arange(next_spBegin, next_spEnd)[mask]
                            candidate_drs = delta_r[mask]

                            inner += list(candidate_indices[candidate_drs < 0])
                            outer += list(candidate_indices[candidate_drs > 0])
                            continue

                        # layer-to-layer doublets
                        layerGeo = detModel.layers[next_layer]
                        isBarrel = layerGeo.type == 0
                        refCoord = layerGeo.refCoord

                        # geometry cut
                        if isBarrel and abs(refCoord - spmR) > constants.maxDoubletLength:
                            continue

                        if isBarrel:
                            minCoord = constants.zMinus + refCoord * (spmZ - constants.zMinus) / spmR
                            maxCoord = constants.zPlus + refCoord * (spmZ - constants.zPlus) / spmR
                        else:
                            minCoord = spmR * (refCoord - constants.zMinus) / (spmZ - constants.zMinus)
                            maxCoord = spmR * (refCoord - constants.zPlus) / (spmZ - constants.zPlus)

                        if minCoord > maxCoord:
                            minCoord, maxCoord = maxCoord, minCoord

                        if layerGeo.maxBound < minCoord or layerGeo.minBound > maxCoord:
                            continue

                        z_cand = spStorage.z[next_spBegin:next_spEnd]
                        r_cand = spStorage.r[next_spBegin:next_spEnd]
                        isPixel2 = spStorage.type[next_spBegin:next_spEnd]

                        spCoord = z_cand if isBarrel else r_cand
                        inside_bounds = (spCoord >= minCoord) & (spCoord <= maxCoord)

                        delta_r = r_cand - spmR
                        delta_z = z_cand - spmZ
                        theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                        mask_valid = inside_bounds & \
                                     (np.abs(delta_r) >= constants.minDoubletLength) & \
                                     (np.abs(delta_r) <= constants.maxDoubletLength) & \
                                     (np.abs(theta) < constants.maxCtg)

                        if not constants.doPSS:
                            mask_pss = ~((delta_r < 0) & (~isPixel) & isPixel2)
                            mask_valid &= mask_pss

                        outZ = constants.maxOuterRadius * theta
                        proj_mask = (outZ >= constants.minOuterZ) & (outZ <= constants.maxOuterZ)
                        mask_valid &= proj_mask

                        candidate_indices = np.arange(next_spBegin, next_spEnd)[mask_valid]
                        candidate_drs = delta_r[mask_valid]

                        inner += list(candidate_indices[candidate_drs < 0])
                        outer += list(candidate_indices[candidate_drs > 0])

                if inner or outer:
                    doubletsStorage.spmIdx.append(spmIdx)

                    doubletsStorage.innerStart.append(len(doubletsStorage.inner))
                    doubletsStorage.inner += inner
                    doubletsStorage.nI += len(inner)

                    doubletsStorage.outerStart.append(len(doubletsStorage.outer))
                    doubletsStorage.outer += outer
                    doubletsStorage.nO += len(outer)

def doublet_making_vectorized(constants, spStorage, detModel, doubletsStorage):
    """
    Complete and vectorized doublet making.
    Keeps original doubletsStorage structure.
    """
    for sliceIdx in range(constants.nPhiSlices):
        for layerIdx in range(constants.nLayers):
            slr = spStorage.phiSlices[sliceIdx]
            spBegin = slr.layerBegin[layerIdx]
            spEnd = slr.layerEnd[layerIdx]
            
            N_hits = spEnd - spBegin
            if N_hits == 0:
                continue

            spR = spStorage.r[spBegin:spEnd]
            spZ = spStorage.z[spBegin:spEnd]
            spType = spStorage.type[spBegin:spEnd]

            # Prepare storage for hits in this (slice, layer)
            inner_all = [[] for _ in range(N_hits)]
            outer_all = [[] for _ in range(N_hits)]

            for deltaSlice in range(-1, 2):
                nextSlice = (sliceIdx + deltaSlice) % constants.nPhiSlices
                next_slr = spStorage.phiSlices[nextSlice]

                for next_layer in range(constants.nLayers):
                    next_spBegin = next_slr.layerBegin[next_layer]
                    next_spEnd = next_slr.layerEnd[next_layer]
                    M_cand = next_spEnd - next_spBegin
                    if M_cand == 0:
                        continue

                    # Skip same layer & different slice
                    if next_layer == layerIdx and deltaSlice != 0:
                        continue

                    r_cand = spStorage.r[next_spBegin:next_spEnd]
                    z_cand = spStorage.z[next_spBegin:next_spEnd]
                    type_cand = spStorage.type[next_spBegin:next_spEnd]

                    # same layer short doublets
                    if next_layer == layerIdx:
                        delta_r = r_cand[None, :] - spR[:, None]
                        delta_z = z_cand[None, :] - spZ[:, None]
                        theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                        mask_rad = np.abs(delta_r) < 10
                        mask_theta = np.abs(theta) < constants.maxCtg
                        mask = mask_rad & mask_theta

                        candidate_indices = np.arange(next_spBegin, next_spEnd)[None, :].repeat(N_hits, axis=0)
                        inner_mask = (mask) & (delta_r < 0)
                        outer_mask = (mask) & (delta_r > 0)

                        for i in range(N_hits):
                            inner_all[i].extend(candidate_indices[i][inner_mask[i]].tolist())
                            outer_all[i].extend(candidate_indices[i][outer_mask[i]].tolist())
                        continue

                    # layer-to-layer doublets
                    layerGeo = detModel.layers[next_layer]
                    isBarrel = layerGeo.type == 0
                    refCoord = layerGeo.refCoord

                    if isBarrel and np.all(np.abs(refCoord - spR) > constants.maxDoubletLength):
                        continue

                    if isBarrel:
                        minCoord = constants.zMinus + refCoord * (spZ - constants.zMinus) / spR
                        maxCoord = constants.zPlus + refCoord * (spZ - constants.zPlus) / spR
                    else:
                        minCoord = spR * (refCoord - constants.zMinus) / (spZ - constants.zMinus)
                        maxCoord = spR * (refCoord - constants.zPlus) / (spZ - constants.zPlus)

                    minCoord, maxCoord = np.minimum(minCoord, maxCoord), np.maximum(minCoord, maxCoord)

                    spCoord = z_cand[None, :] if isBarrel else r_cand[None, :]
                    inside_bounds = (spCoord >= minCoord[:, None]) & (spCoord <= maxCoord[:, None])

                    delta_r = r_cand[None, :] - spR[:, None]
                    delta_z = z_cand[None, :] - spZ[:, None]
                    theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                    mask_valid = inside_bounds & \
                                (np.abs(delta_r) >= constants.minDoubletLength) & \
                                (np.abs(delta_r) <= constants.maxDoubletLength) & \
                                (np.abs(theta) < constants.maxCtg)

                    if not constants.doPSS:
                        mask_pss = ~((delta_r < 0) & (~spType[:, None]) & type_cand[None, :])
                        mask_valid &= mask_pss

                    outZ = constants.maxOuterRadius * theta
                    proj_mask = (outZ >= constants.minOuterZ) & (outZ <= constants.maxOuterZ)
                    mask_valid &= proj_mask

                    candidate_indices = np.arange(next_spBegin, next_spEnd)[None, :].repeat(N_hits, axis=0)
                    inner_mask = mask_valid & (delta_r < 0)
                    outer_mask = mask_valid & (delta_r > 0)

                    for i in range(N_hits):
                        inner_all[i].extend(candidate_indices[i][inner_mask[i]].tolist())
                        outer_all[i].extend(candidate_indices[i][outer_mask[i]].tolist())

            # store results into doubletsStorage
            for idx_local, inner, outer in zip(range(spBegin, spEnd), inner_all, outer_all):
                if inner or outer:
                    doubletsStorage.spmIdx.append(idx_local)
                    doubletsStorage.innerStart.append(len(doubletsStorage.inner))
                    doubletsStorage.inner += inner
                    doubletsStorage.nI += len(inner)

                    doubletsStorage.outerStart.append(len(doubletsStorage.outer))
                    doubletsStorage.outer += outer
                    doubletsStorage.nO += len(outer)


def doublet_making_vectorized_outer_only(constants, spStorage, detModel, doubletsStorage):
    """
    Vectorized doublet making — only builds OUTER doublets (memory-optimized).
    Keeps doubletsStorage output format compatible with structures_to_doublets3.
    """

    for sliceIdx in range(constants.nPhiSlices):
        for layerIdx in range(constants.nLayers):
            slr = spStorage.phiSlices[sliceIdx]
            spBegin = slr.layerBegin[layerIdx]
            spEnd = slr.layerEnd[layerIdx]

            N_hits = spEnd - spBegin
            if N_hits == 0:
                continue

            spR = spStorage.r[spBegin:spEnd]
            spZ = spStorage.z[spBegin:spEnd]
            spType = spStorage.type[spBegin:spEnd]

            # Prepare storage for hits in this (slice, layer)
            outer_all = [[] for _ in range(N_hits)]

            for deltaSlice in range(-1, 2):
                nextSlice = (sliceIdx + deltaSlice) % constants.nPhiSlices
                next_slr = spStorage.phiSlices[nextSlice]

                for next_layer in range(constants.nLayers):
                #for next_layer in [layerIdx, layerIdx+1]:
                    next_spBegin = next_slr.layerBegin[next_layer]
                    next_spEnd = next_slr.layerEnd[next_layer]
                    M_cand = next_spEnd - next_spBegin
                    if M_cand == 0:
                        continue

                    # Skip same layer & different slice
                    if next_layer == layerIdx and deltaSlice != 0:
                        continue

                    r_cand = spStorage.r[next_spBegin:next_spEnd]
                    z_cand = spStorage.z[next_spBegin:next_spEnd]
                    type_cand = spStorage.type[next_spBegin:next_spEnd]

                    # same layer short doublets
                    if next_layer == layerIdx:
                        delta_r = r_cand[None, :] - spR[:, None]
                        delta_z = z_cand[None, :] - spZ[:, None]
                        theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                        mask_rad = np.abs(delta_r) < 10
                        mask_theta = np.abs(theta) < constants.maxCtg
                        mask_valid = mask_rad & mask_theta & (delta_r > 0)

                        cand_indices_1d = np.arange(next_spBegin, next_spEnd)
                        active_rows = np.nonzero(mask_valid.any(axis=1))[0]

                        for i in active_rows:
                            outer_hits = cand_indices_1d[mask_valid[i]]
                            if outer_hits.size > 0:
                                outer_all[i].extend(outer_hits.tolist())
                        continue

                    # layer-to-layer doublets
                    layerGeo = detModel.layers[next_layer]
                    isBarrel = layerGeo.type == 0
                    refCoord = layerGeo.refCoord

                    if isBarrel and np.all(np.abs(refCoord - spR) > constants.maxDoubletLength):
                        continue

                    # geometry range check
                    if isBarrel:
                        minCoord = constants.zMinus + refCoord * (spZ - constants.zMinus) / spR
                        maxCoord = constants.zPlus + refCoord * (spZ - constants.zPlus) / spR
                    else:
                        minCoord = spR * (refCoord - constants.zMinus) / (spZ - constants.zMinus)
                        maxCoord = spR * (refCoord - constants.zPlus) / (spZ - constants.zPlus)

                    minCoord, maxCoord = np.minimum(minCoord, maxCoord), np.maximum(minCoord, maxCoord)

                    spCoord = z_cand[None, :] if isBarrel else r_cand[None, :]
                    inside_bounds = (spCoord >= minCoord[:, None]) & (spCoord <= maxCoord[:, None])

                    delta_r = r_cand[None, :] - spR[:, None]
                    delta_z = z_cand[None, :] - spZ[:, None]
                    theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                    mask_valid = inside_bounds & \
                                (np.abs(delta_r) >= constants.minDoubletLength) & \
                                (np.abs(delta_r) <= constants.maxDoubletLength) & \
                                (np.abs(theta) < constants.maxCtg)

                    if not constants.doPSS:
                        mask_pss = ~((delta_r < 0) & (~spType[:, None]) & type_cand[None, :])
                        mask_valid &= mask_pss

                    outZ = constants.maxOuterRadius * theta
                    proj_mask = (outZ >= constants.minOuterZ) & (outZ <= constants.maxOuterZ)
                    mask_valid &= proj_mask & (delta_r > 0)  # only outer

                    cand_indices_1d = np.arange(next_spBegin, next_spEnd)
                    active_rows = np.nonzero(mask_valid.any(axis=1))[0]

                    for i in active_rows:
                        outer_hits = cand_indices_1d[mask_valid[i]]
                        if outer_hits.size > 0:
                            outer_all[i].extend(outer_hits.tolist())

            # store results into doubletsStorage
            for idx_local, outer in zip(range(spBegin, spEnd), outer_all):
                if outer:
                    doubletsStorage.spmIdx.append(idx_local)
                    doubletsStorage.outerStart.append(len(doubletsStorage.outer))
                    doubletsStorage.outer += outer
                    doubletsStorage.nO += len(outer)

def doublet_making_last(constants, spStorage, detModel, doubletsStorage):
    """
    Build OUTER doublets using φ–z 2D grid (memory optimized).
    Supports dual zSliceWidth: 
        - inner layer uses zBinOut
        - outer layer uses zBinIn
    Keeps doubletsStorage format compatible with structures_to_doublets3.
    """

    Nphi = constants.nPhiSlices

    for layerIdx in range(constants.nLayers - 1):
        next_layer = layerIdx + 1

        # For each phi slice
        for sliceIdx in range(Nphi):

            beginI = spStorage.phiSlices[sliceIdx].layerBegin[layerIdx]
            endI   = spStorage.phiSlices[sliceIdx].layerEnd[layerIdx]

            N_hits = endI - beginI
            if N_hits == 0:
                continue

            # coordinates of inner hits
            spR = spStorage.r[beginI:endI]
            spZ = spStorage.z[beginI:endI]
            spType = spStorage.type[beginI:endI]

            outer_all = [[] for _ in range(N_hits)]

            # Loop over inner hits
            for iA in range(N_hits):
                hi = beginI + iA
                phiBin_i = spStorage.phiBin[hi]
                zBin_i   = spStorage.zBinOut[hi]  # inner uses zBinOut

                # φ window ±1
                for dp in (-1, 0, 1):
                    phiB = (phiBin_i + dp) % Nphi

                    # z window ±1
                    for dz in (-1, 0, 1):
                        zbB = zBin_i + dz

                        # 🔹安全检查，取 grid 的长度
                        grid_layer_phi = spStorage.gridIn[next_layer][phiB]
                        if not (0 <= zbB < len(grid_layer_phi)):
                            continue

                        candList = grid_layer_phi[zbB]
                        if not candList:
                            continue

                        cand = np.array(candList, dtype=np.int32)

                        r_cand = spStorage.r[cand]
                        z_cand = spStorage.z[cand]
                        type_cand = spStorage.type[cand]

                        # Geometry range check
                        layerGeo = detModel.layers[next_layer]
                        isBarrel = layerGeo.type == 0
                        refCoord = layerGeo.refCoord

                        if isBarrel and abs(refCoord - spR[iA]) > constants.maxDoubletLength:
                            continue

                        if isBarrel:
                            minCoord = constants.zMinus + refCoord * (spZ[iA] - constants.zMinus) / spR[iA]
                            maxCoord = constants.zPlus  + refCoord * (spZ[iA] - constants.zPlus)  / spR[iA]
                        else:
                            minCoord = spR[iA] * (refCoord - constants.zMinus) / (spZ[iA] - constants.zMinus)
                            maxCoord = spR[iA] * (refCoord - constants.zPlus)  / (spZ[iA] - constants.zPlus)

                        minCoord, maxCoord = min(minCoord, maxCoord), max(minCoord, maxCoord)
                        spCoord = z_cand if isBarrel else r_cand
                        inside_bounds = (spCoord >= minCoord) & (spCoord <= maxCoord)

                        dR = r_cand - spR[iA]
                        dZ = z_cand - spZ[iA]
                        theta = dZ / np.where(dR == 0, 1e-6, dR)

                        mask_valid = inside_bounds & \
                                     (np.abs(dR) >= constants.minDoubletLength) & \
                                     (np.abs(dR) <= constants.maxDoubletLength) & \
                                     (np.abs(theta) < constants.maxCtg) & \
                                     (dR > 0)

                        if not constants.doPSS:
                            mask_pss = ~((dR < 0) & (~spType[iA]) & type_cand)
                            mask_valid &= mask_pss

                        outZ = constants.maxOuterRadius * theta
                        proj_mask = (outZ >= constants.minOuterZ) & (outZ <= constants.maxOuterZ)
                        mask_valid &= proj_mask

                        goods = cand[mask_valid]
                        if len(goods):
                            outer_all[iA].extend(goods.tolist())

            # store results into doubletsStorage
            for idx_local, outer in zip(range(beginI, endI), outer_all):
                if outer:
                    doubletsStorage.spmIdx.append(idx_local)
                    doubletsStorage.outerStart.append(len(doubletsStorage.outer))
                    doubletsStorage.outer += outer
                    doubletsStorage.nO += len(outer)


def doublet_making_layer(constants, spStorage, detModel, doubletsStorage):
    """
    Vectorized doublet making — only builds OUTER doublets (memory-optimized).
    Keeps doubletsStorage output format compatible with structures_to_doublets3.
    """

    for sliceIdx in range(constants.nPhiSlices):
        for layerIdx in range(constants.nLayers-1):
            slr = spStorage.phiSlices[sliceIdx]
            spBegin = slr.layerBegin[layerIdx]
            spEnd = slr.layerEnd[layerIdx]

            N_hits = spEnd - spBegin
            if N_hits == 0:
                continue

            spR = spStorage.r[spBegin:spEnd]
            spZ = spStorage.z[spBegin:spEnd]
            spType = spStorage.type[spBegin:spEnd]

            # Prepare storage for hits in this (slice, layer)
            outer_all = [[] for _ in range(N_hits)]

            for deltaSlice in range(-1, 2):
                nextSlice = (sliceIdx + deltaSlice) % constants.nPhiSlices
                next_slr = spStorage.phiSlices[nextSlice]

                #for next_layer in range(constants.nLayers):
                for next_layer in [layerIdx+1]:
                    next_spBegin = next_slr.layerBegin[next_layer]
                    next_spEnd = next_slr.layerEnd[next_layer]
                    M_cand = next_spEnd - next_spBegin
                    if M_cand == 0:
                        continue

                    r_cand = spStorage.r[next_spBegin:next_spEnd]
                    z_cand = spStorage.z[next_spBegin:next_spEnd]
                    type_cand = spStorage.type[next_spBegin:next_spEnd]

                    # layer-to-layer doublets
                    layerGeo = detModel.layers[next_layer]
                    isBarrel = layerGeo.type == 0
                    refCoord = layerGeo.refCoord

                    if isBarrel and np.all(np.abs(refCoord - spR) > constants.maxDoubletLength):
                        continue

                    # geometry range check
                    if isBarrel:
                        minCoord = constants.zMinus + refCoord * (spZ - constants.zMinus) / spR
                        maxCoord = constants.zPlus + refCoord * (spZ - constants.zPlus) / spR
                    else:
                        minCoord = spR * (refCoord - constants.zMinus) / (spZ - constants.zMinus)
                        maxCoord = spR * (refCoord - constants.zPlus) / (spZ - constants.zPlus)

                    minCoord, maxCoord = np.minimum(minCoord, maxCoord), np.maximum(minCoord, maxCoord)

                    spCoord = z_cand[None, :] if isBarrel else r_cand[None, :]
                    inside_bounds = (spCoord >= minCoord[:, None]) & (spCoord <= maxCoord[:, None])

                    delta_r = r_cand[None, :] - spR[:, None]
                    delta_z = z_cand[None, :] - spZ[:, None]
                    theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                    mask_valid = inside_bounds & \
                                (np.abs(delta_r) >= constants.minDoubletLength) & \
                                (np.abs(delta_r) <= constants.maxDoubletLength) & \
                                (np.abs(theta) < constants.maxCtg)

                    if not constants.doPSS:
                        mask_pss = ~((delta_r < 0) & (~spType[:, None]) & type_cand[None, :])
                        mask_valid &= mask_pss

                    outZ = constants.maxOuterRadius * theta
                    proj_mask = (outZ >= constants.minOuterZ) & (outZ <= constants.maxOuterZ)
                    mask_valid &= proj_mask & (delta_r > 0)  # only outer

                    cand_indices_1d = np.arange(next_spBegin, next_spEnd)
                    active_rows = np.nonzero(mask_valid.any(axis=1))[0]

                    for i in active_rows:
                        outer_hits = cand_indices_1d[mask_valid[i]]
                        if outer_hits.size > 0:
                            outer_all[i].extend(outer_hits.tolist())

            # store results into doubletsStorage
            for idx_local, outer in zip(range(spBegin, spEnd), outer_all):
                if outer:
                    doubletsStorage.spmIdx.append(idx_local)
                    doubletsStorage.outerStart.append(len(doubletsStorage.outer))
                    doubletsStorage.outer += outer
                    doubletsStorage.nO += len(outer)

def doublet_making_layer2(constants, spStorage, detModel, doubletsStorage):
    """
    Vectorized doublet making — only builds OUTER doublets (memory-optimized).
    Keeps doubletsStorage output format compatible with structures_to_doublets3.
    
    Added: Hard dz filter depending on layer pairs:
        0-1, 1-2, 2-3 -> |dz| < 180
        3-4, 4-5, 5-6, 6-7 -> |dz| < 320
        7-8, 8-9 -> |dz| < 250
    """

    for sliceIdx in range(constants.nPhiSlices):
        for layerIdx in range(constants.nLayers-1):
            slr = spStorage.phiSlices[sliceIdx]
            spBegin = slr.layerBegin[layerIdx]
            spEnd = slr.layerEnd[layerIdx]

            N_hits = spEnd - spBegin
            if N_hits == 0:
                continue

            spR = spStorage.r[spBegin:spEnd]
            spZ = spStorage.z[spBegin:spEnd]
            spType = spStorage.type[spBegin:spEnd]

            # Prepare storage for hits in this (slice, layer)
            outer_all = [[] for _ in range(N_hits)]

            for deltaSlice in range(-1, 2):
                nextSlice = (sliceIdx + deltaSlice) % constants.nPhiSlices
                next_slr = spStorage.phiSlices[nextSlice]

                for next_layer in [layerIdx+1]:
                    next_spBegin = next_slr.layerBegin[next_layer]
                    next_spEnd = next_slr.layerEnd[next_layer]
                    M_cand = next_spEnd - next_spBegin
                    if M_cand == 0:
                        continue

                    r_cand = spStorage.r[next_spBegin:next_spEnd]
                    z_cand = spStorage.z[next_spBegin:next_spEnd]
                    type_cand = spStorage.type[next_spBegin:next_spEnd]

                    # layer-to-layer doublets
                    layerGeo = detModel.layers[next_layer]
                    isBarrel = layerGeo.type == 0
                    refCoord = layerGeo.refCoord

                    if isBarrel and np.all(np.abs(refCoord - spR) > constants.maxDoubletLength):
                        continue

                    # geometry range check
                    if isBarrel:
                        minCoord = constants.zMinus + refCoord * (spZ - constants.zMinus) / spR
                        maxCoord = constants.zPlus + refCoord * (spZ - constants.zPlus) / spR
                    else:
                        minCoord = spR * (refCoord - constants.zMinus) / (spZ - constants.zMinus)
                        maxCoord = spR * (refCoord - constants.zPlus) / (spZ - constants.zPlus)

                    minCoord, maxCoord = np.minimum(minCoord, maxCoord), np.maximum(minCoord, maxCoord)

                    spCoord = z_cand[None, :] if isBarrel else r_cand[None, :]
                    inside_bounds = (spCoord >= minCoord[:, None]) & (spCoord <= maxCoord[:, None])

                    delta_r = r_cand[None, :] - spR[:, None]
                    delta_z = z_cand[None, :] - spZ[:, None]
                    theta = delta_z / np.where(delta_r == 0, 1e-6, delta_r)

                    mask_valid = inside_bounds & \
                                (np.abs(delta_r) >= constants.minDoubletLength) & \
                                (np.abs(delta_r) <= constants.maxDoubletLength) & \
                                (np.abs(theta) < constants.maxCtg)

                    if not constants.doPSS:
                        mask_pss = ~((delta_r < 0) & (~spType[:, None]) & type_cand[None, :])
                        mask_valid &= mask_pss

                    # --- HARD dz FILTER BASED ON LAYER PAIRS ---
                    dz = np.abs(delta_z)
                    if layerIdx in [0, 1, 2]:
                        dz_max = 180
                    elif layerIdx in [3, 4, 5, 6]:
                        dz_max = 320
                    elif layerIdx in [7, 8]:
                        dz_max = 250
                    else:
                        dz_max = np.inf
                    mask_valid &= (dz <= dz_max)

                    outZ = constants.maxOuterRadius * theta
                    proj_mask = (outZ >= constants.minOuterZ) & (outZ <= constants.maxOuterZ)
                    mask_valid &= proj_mask & (delta_r > 0)  # only outer

                    cand_indices_1d = np.arange(next_spBegin, next_spEnd)
                    active_rows = np.nonzero(mask_valid.any(axis=1))[0]

                    for i in active_rows:
                        outer_hits = cand_indices_1d[mask_valid[i]]
                        if outer_hits.size > 0:
                            outer_all[i].extend(outer_hits.tolist())

            # store results into doubletsStorage
            for idx_local, outer in zip(range(spBegin, spEnd), outer_all):
                if outer:
                    doubletsStorage.spmIdx.append(idx_local)
                    doubletsStorage.outerStart.append(len(doubletsStorage.outer))
                    doubletsStorage.outer += outer
                    doubletsStorage.nO += len(outer)

