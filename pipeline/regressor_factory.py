import numpy as np
import xgboost as xgb
from quantile_forest import RandomForestQuantileRegressor
from tabpfn import TabPFNRegressor
import warnings

# ──────────────────────────────────────────────────────────────────────────────
# TabICLv2 backbone singleton.
# With 375 models (15 joints × 25 horizons), creating 375 TabICLRegressor
# instances accumulates transformer weights in VRAM 375 times → OOM.
# Solution: one shared TabICLRegressor per device (singleton pattern).
# Each wrapper stores its training context as CPU numpy arrays, then
# JIT-fits the shared backbone at predict() time.
# VRAM footprint stays constant regardless of the number of models.
# ──────────────────────────────────────────────────────────────────────────────
_TABICL_SINGLETON: dict = {}  # key: str(device) → TabICLRegressor

warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
warnings.filterwarnings("ignore", category=UserWarning, module="pytabkit")

class XGBQuantileWrapper:
    """
    XGBoost wrapper for quantile regression.

    Uses XGBoost's 'reg:quantileerror' objective to estimate the (1 - alpha)
    quantile of the target distribution.
    """
    def __init__(self, alpha: float, n_estimators: int, max_depth: int, random_state: int, xgb_kwargs: dict):
        self.target_quantile = 1.0 - alpha
        device = xgb_kwargs.get('device', 'cpu')

        self.model = xgb.XGBRegressor(
            objective='reg:quantileerror',
            quantile_alpha=np.array([self.target_quantile]),
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            tree_method='hist',
            device=device,
            learning_rate=xgb_kwargs.get('learning_rate', 0.1),
            subsample=xgb_kwargs.get('subsample', 1.0),
            colsample_bytree=xgb_kwargs.get('colsample_bytree', 1.0),
            min_child_weight=xgb_kwargs.get('min_child_weight', 1),
            n_jobs=-1 if device == 'cpu' else None
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        if preds.ndim > 1:
            preds = preds[:, 0]
        return preds

class TabPFNQuantileWrapper:
    """
    TabPFN wrapper for in-context quantile regression.

    TabPFN is a pre-trained model that performs in-context learning: fit()
    stores training data, and predict() uses it as context for Bayesian
    inference.

    Uses output_type="quantiles" to obtain the (1 - alpha) quantile,
    matching the behaviour of XGBQuantileWrapper and QRF.

    predict_batch_size splits the test set into batches during inference
    to avoid CUDA OOM (the CHICO test set has ~61k samples).
    """
    def __init__(self, alpha: float, device: str = 'cpu', predict_batch_size: int = 2000):
        self.target_quantile = 1.0 - alpha
        self.predict_batch_size = predict_batch_size
        # fit_mode="fit_with_cache": pre-computes the KV representation of the
        # training set during fit(), making subsequent predict() calls faster.
        self.model = TabPFNRegressor(device=device, fit_mode="fit_with_cache")

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict in batches to avoid CUDA OOM on large datasets."""
        n = X.shape[0]
        if self.predict_batch_size <= 0 or n <= self.predict_batch_size:
            preds = self.model.predict(X, output_type="quantiles", quantiles=[self.target_quantile])
            return preds[0]

        results = []
        for start in range(0, n, self.predict_batch_size):
            batch = X[start : start + self.predict_batch_size]
            preds = self.model.predict(batch, output_type="quantiles", quantiles=[self.target_quantile])
            results.append(preds[0])
        return np.concatenate(results, axis=0)

class TabICLQuantileWrapper:
    """
    TabICLv2 wrapper for zero-shot quantile regression.

    VRAM-safe architecture for 375-model pipelines (15 joints × 25 horizons):

    Problem: each instance calling TabICLRegressor() in __init__ and model.fit()
    in fit() accumulates transformer weights (+ training context) in VRAM for
    every (j, h). With 375 models → VRAM saturates and inference slows down.

    Solution: backbone singleton (one TabICLRegressor per device in VRAM).
    - __init__: retrieves or creates the singleton from _TABICL_SINGLETON
    - fit():    stores context as CPU numpy arrays (no GPU memory used)
    - predict(): JIT-fits the backbone with the CPU context, runs inference,
                 then calls torch.cuda.empty_cache() to free temporary tensors.

    Args:
        subsample_size: if > 0, samples N points from the training set before
                        fitting. Reduces inference time ~linearly with N_train.
                        Recommended: 0 (use all) or 1000–4000 for ablations.
                        Below 300 quality degrades significantly.
    """

    def __init__(
        self,
        alpha: float,
        device: str | None = None,
        predict_batch_size: int = 4000,
        subsample_size: int = 0,
        random_state: int = 42,
    ):
        self.target_quantile = round(1.0 - alpha, 4)
        self.predict_batch_size = predict_batch_size
        self.subsample_size = subsample_size
        self.rng = np.random.default_rng(random_state)
        self._device = device
        # Training context (CPU numpy): populated by fit(), consumed by predict()
        self._X_ctx: np.ndarray | None = None
        self._y_ctx: np.ndarray | None = None
        # Ensure the backbone singleton exists (weights loaded once)
        _key = str(device)
        if _key not in _TABICL_SINGLETON:
            from tabicl import TabICLRegressor
            _TABICL_SINGLETON[_key] = TabICLRegressor(device=device)

    @property
    def _backbone(self):
        """Reference to the shared backbone (singleton per device)."""
        return _TABICL_SINGLETON[str(self._device)]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabICLQuantileWrapper":
        """Store the training context as CPU numpy. Does not touch VRAM."""
        if self.subsample_size > 0 and len(X) > self.subsample_size:
            idx = self.rng.choice(len(X), size=self.subsample_size, replace=False)
            X, y = X[idx], y[idx]
        # Explicit copy: X/y may be views into larger arrays
        self._X_ctx = X.copy()
        self._y_ctx = y.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        JIT-fit the shared backbone with this instance's context,
        then run batched inference. Frees temporary VRAM on completion.

        Returns:
            np.ndarray shape (n_samples,)
        """
        if self._X_ctx is None:
            raise RuntimeError("predict() called before fit(): training context is missing.")
        self._backbone.fit(self._X_ctx, self._y_ctx)

        n = X.shape[0]
        if self.predict_batch_size <= 0 or n <= self.predict_batch_size:
            out = self._backbone.predict(X, output_type="quantiles", alphas=[self.target_quantile])
            result = out[:, 0].ravel()
        else:
            results = []
            for start in range(0, n, self.predict_batch_size):
                batch = X[start : start + self.predict_batch_size]
                out = self._backbone.predict(batch, output_type="quantiles", alphas=[self.target_quantile])
                results.append(out[:, 0])
            result = np.concatenate(results, axis=0)

        # Free temporary VRAM tensors (context + forward pass outputs)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        return result


class LGBMQuantileWrapper:
    """
    LightGBM wrapper for quantile regression.

    Uses LightGBM's 'quantile' objective to estimate the (1-alpha) quantile.
    Often faster than XGB on CPU; scales well across all available CPU cores.
    """

    def __init__(
        self,
        alpha: float,
        n_estimators: int = 100,
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ):
        import lightgbm as lgb
        self.target_quantile = 1.0 - alpha
        self.model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=self.target_quantile,
            n_estimators=n_estimators,
            num_leaves=num_leaves,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LGBMQuantileWrapper":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Returns:
            np.ndarray shape (n_samples,) — (1-alpha) quantile for each sample.
        """
        return self.model.predict(X).ravel()


class RealMLPQuantileWrapper:
    """
    RealMLP (pytabkit) wrapper for quantile regression via pinball loss.

    Supports two variants:
    - 'td'  : RealMLP_TD_Regressor  — full network, more expressive, ~7-8 h / 375 models
    - 'td_s': RealMLP_TD_S_Regressor — small network, faster, ~1-2 h / 375 models

    n_epochs caps the maximum number of epochs (library default: 256).
    """

    def __init__(
        self,
        alpha: float,
        device: str = "cpu",
        random_state: int = 42,
        variant: str = "td_s",
        n_epochs: int | None = 64,
    ):
        self.target_quantile = 1.0 - alpha
        kwargs = dict(
            train_metric_name=f"pinball({self.target_quantile:.4f})",
            device=device,
            random_state=random_state,
        )
        if n_epochs is not None:
            kwargs["n_epochs"] = n_epochs

        if variant == "td_s":
            from pytabkit import RealMLP_TD_S_Regressor
            self.model = RealMLP_TD_S_Regressor(**kwargs)
        else:
            from pytabkit import RealMLP_TD_Regressor
            self.model = RealMLP_TD_Regressor(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RealMLPQuantileWrapper":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Returns:
            np.ndarray shape (n_samples,) — (1-alpha) quantile for each sample.
        """
        return self.model.predict(X).ravel()


def build_regressor(config: dict) -> XGBQuantileWrapper | TabPFNQuantileWrapper | TabICLQuantileWrapper | LGBMQuantileWrapper | RealMLPQuantileWrapper | object:
    """
    Factory: instantiate the quantile regressor specified in config['active_model'].

    Supported models:
    - 'qrf':       RandomForestQuantileRegressor (quantile_forest) — native quantile.
    - 'xgb':       XGBQuantileWrapper — XGBoost with 'reg:quantileerror' objective.
    - 'tabpfn':    TabPFNQuantileWrapper — TabPFN in-context learning (KV cache).
    - 'tabicl':    TabICLQuantileWrapper — TabICLv2 zero-shot foundation model.
    - 'lgbm':      LGBMQuantileWrapper — LightGBM 'quantile' objective; CPU, fast.
    - 'realmlp':   RealMLPQuantileWrapper — RealMLP_TD (pytabkit) with pinball loss.
    - 'realmlp_s': RealMLPQuantileWrapper — RealMLP_TD_S (small, faster).

    The trained quantile is (1 - alpha), where alpha is the conformal
    non-coverage level.

    Args:
        config: Runtime config with 'active_model', 'current_run'
                (alpha, n_estimators, max_depth, ...) and 'model_params' (random_state).

    Returns:
        Regressor instance with fit(X, y) / predict(X) interface.
    """
    reg_type = config.get('active_model', 'xgb').lower()
    run_cfg = config['current_run']

    alpha = run_cfg['alpha']
    random_state = config['model_params']['random_state']

    if reg_type == 'qrf':
        return RandomForestQuantileRegressor(
            n_estimators=run_cfg['n_estimators'],
            max_depth=run_cfg['max_depth'],
            random_state=random_state,
            default_quantiles=[1.0 - alpha],
            n_jobs=-1,
        )
    elif reg_type == 'xgb':
        return XGBQuantileWrapper(
            alpha=alpha,
            n_estimators=run_cfg['n_estimators'],
            max_depth=run_cfg['max_depth'],
            random_state=random_state,
            xgb_kwargs=run_cfg
        )
    elif reg_type == 'tabpfn':
        return TabPFNQuantileWrapper(
            alpha=alpha,
            device=run_cfg.get('device', 'cpu'),
            predict_batch_size=run_cfg.get('predict_batch_size', 2000),
        )
    elif reg_type == 'tabicl':
        return TabICLQuantileWrapper(
            alpha=alpha,
            device=run_cfg.get('device', None),  # None = auto-detect GPU
            predict_batch_size=run_cfg.get('predict_batch_size', 4000),
            subsample_size=run_cfg.get('subsample_size', 0),
            random_state=random_state,
        )
    elif reg_type == 'lgbm':
        return LGBMQuantileWrapper(
            alpha=alpha,
            n_estimators=run_cfg.get('n_estimators', 100),
            num_leaves=run_cfg.get('num_leaves', 31),
            max_depth=run_cfg.get('max_depth', -1),
            learning_rate=run_cfg.get('learning_rate', 0.1),
            random_state=random_state,
        )
    elif reg_type in ('realmlp', 'realmlp_s'):
        return RealMLPQuantileWrapper(
            alpha=alpha,
            device=run_cfg.get('device', 'cpu'),
            random_state=random_state,
            variant='td_s' if reg_type == 'realmlp_s' else 'td',
            n_epochs=run_cfg.get('n_epochs', 64),
        )
    else:
        raise ValueError(f"Unknown regressor '{reg_type}'. Choose from: qrf, xgb, tabpfn, tabicl, lgbm, realmlp, realmlp_s.")
