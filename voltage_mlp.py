"""A scaled neural baseline that respects constant features and bus setpoints."""
import numpy as np
import joblib
from pathlib import Path
from project_paths import IMPROVED_RUN_DIR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class VoltageMLP:
    def __init__(self, hidden=(32, 32), alpha=0.1, seed=42):
        self.hidden, self.alpha, self.seed = hidden, alpha, seed

    def fit(self, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.input_mask = np.std(x, axis=0) > 1e-8
        self.output_mask = np.std(y, axis=0) > 1e-7
        self.output_mean = y.mean(axis=0)
        self.x_scaler = StandardScaler().fit(x[:, self.input_mask])
        self.y_scaler = StandardScaler().fit(y[:, self.output_mask])
        self.model = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh",
                                  solver="lbfgs", alpha=self.alpha, max_iter=1200,
                                  max_fun=20000, tol=1e-8, random_state=self.seed)
        self.model.fit(self.x_scaler.transform(x[:, self.input_mask]),
                       self.y_scaler.transform(y[:, self.output_mask]))
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.input_mask) or not np.isfinite(x).all():
            raise ValueError("Expected a finite sample-by-feature matrix with the training feature order")
        result = np.broadcast_to(self.output_mean, (len(x), len(self.output_mean))).copy()
        result[:, self.output_mask] = self.y_scaler.inverse_transform(
            self.model.predict(self.x_scaler.transform(x[:, self.input_mask])))
        return result


def features_for_rows(rows):
    result = []
    for features, _, code in rows:
        indicator = np.zeros(20)
        if code is not None:
            indicator[code] = 1.0
        result.append(np.r_[features, indicator])
    return np.asarray(result, dtype=np.float64)


class MLPVoltageEstimator:
    def __init__(self, run_dir=None):
        directory = Path(run_dir) if run_dir else IMPROVED_RUN_DIR
        self.models = [joblib.load(directory / "models" / f"mlp_seed_{s}.joblib") for s in (42, 123, 456)]

    def predict(self, p_mw, q_mvar, outage_code=None):
        p, q = np.asarray(p_mw, dtype=np.float32), np.asarray(q_mvar, dtype=np.float32)
        if p.shape != (14,) or q.shape != (14,) or not np.isfinite(np.r_[p, q]).all():
            raise ValueError("Expected fourteen finite active and reactive bus loads")
        if outage_code is not None and (not isinstance(outage_code, (int, np.integer)) or not 0 <= outage_code < 20):
            raise ValueError("outage_code must be None or an integer from 0 through 19")
        if outage_code == 18:
            raise ValueError("This branch removal islands the network and is unsupported")
        feature = features_for_rows([(np.r_[p, q], None, outage_code)])
        return np.mean([model.predict(feature)[0] for model in self.models], axis=0)
