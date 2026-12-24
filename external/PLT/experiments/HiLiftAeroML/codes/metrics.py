"""Native surface-area metrics, accumulated in float64."""
import numpy as np


def training_loss(prediction, target, weights):
    numerator = (weights * (prediction - target).square()).sum()
    denominator = (weights * target.square()).sum().clamp_min(1e-30)
    return (numerator / denominator).clamp_min(1e-30).sqrt()


class SurfaceMetrics:
    def __init__(self):
        self.error2 = self.target2 = self.absolute_error = self.absolute_target = self.area = 0.0
        self.points = 0

    def update(self, prediction, target, weights):
        p, t, w = (np.asarray(x, dtype=np.float64).reshape(-1) for x in (prediction, target, weights))
        if p.shape != t.shape or t.shape != w.shape or not all(np.isfinite(x).all() for x in (p, t, w)):
            raise ValueError('Metric arrays must be aligned and finite')
        if (w < 0).any():
            raise ValueError('Negative surface area')
        self.error2 += float(np.sum(w * (p - t)**2, dtype=np.float64))
        self.target2 += float(np.sum(w * t**2, dtype=np.float64))
        self.absolute_error += float(np.sum(w * np.abs(p - t), dtype=np.float64))
        self.absolute_target += float(np.sum(w * np.abs(t), dtype=np.float64))
        self.area += float(np.sum(w, dtype=np.float64))
        self.points += len(w)

    def result(self):
        if self.area <= 0 or self.target2 <= 0 or self.absolute_target <= 0:
            raise ValueError('Zero surface area or undefined relative target norm')
        return {'area_relative_l2': (self.error2 / self.target2)**.5,
                'area_relative_l1': self.absolute_error / self.absolute_target,
                'area_rmse': (self.error2 / self.area)**.5,
                'area_mae': self.absolute_error / self.area,
                'query_points': self.points, 'summed_area_weights_in2': self.area}


def make_metrics(c):
    return SurfaceMetrics()


def metric_summary(results, c):
    keys = ['area_relative_l2', 'area_relative_l1', 'area_rmse', 'area_mae']
    result = {stat: {key: float(fn([r[key] for r in results])) for key in keys}
              for stat, fn in [('mean', np.mean), ('std', np.std), ('median', np.median)]}
    return result
