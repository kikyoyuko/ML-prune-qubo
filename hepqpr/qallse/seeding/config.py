import numpy as np


class SeedingConfig:

    def __init__(self, nLayers=10):
        self.nLayers = nLayers
        self.nPhiSlices = 53
        self.zTolerance = 3.0
        self.maxEta = 2.7
        self.maxDoubletLength = 300.0  # 200.0 # LL: longer, since we added a volume !
        self.minDoubletLength = 10.0
        self.maxOuterRadius = 550.0
        self.doPSS = False
        self.zMinus = -350
        self.zPlus = 350
        self._compute_derived_attrs()

        self.nZBins = 6

    def _compute_derived_attrs(self):
        self.maxTheta = 2 * np.arctan(np.exp(-self.maxEta))
        self.maxCtg = np.cos(self.maxTheta) / np.sin(self.maxTheta) # i think 4 is best
        self.minOuterZ = self.zMinus - self.maxOuterRadius * self.maxCtg - self.zTolerance
        self.maxOuterZ = self.zPlus + self.maxOuterRadius * self.maxCtg + self.zTolerance


class HptSeedingConfig(SeedingConfig):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.zMinus, self.zPlus = -150, 150
        self._compute_derived_attrs()

"""
| 参数               | 数值                   |
| ---------------- | -------------------- |
| nLayers          | 10                   |
| nPhiSlices       | 53                   |
| zTolerance       | 3.0                  |
| maxEta           | 2.7                  |
| maxDoubletLength | 300.0                |
| minDoubletLength | 10.0                 |
| maxOuterRadius   | 550.0                |
| doPSS            | False                |
| zMinus           | -150                 |
| zPlus            | 150                  |
| maxTheta         | 0.13419 rad (~7.69°) |
| maxCtg           | 7.4                  |
| minOuterZ        | -4223                |
| maxOuterZ        | 4223                 |

"""