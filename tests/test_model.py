"""Tests for the property-prediction model layer."""
import numpy as np
import pytest

from autoqchem_plus.featurize.descriptors import Descriptor
from autoqchem_plus.model import (
    BootstrapEnsembleRegressor,
    InMemoryModelRegistry,
    ModelRecord,
    build_feature_matrix,
    compare_feature_sources,
    dataset_hash,
    interval_coverage,
    molecule_features,
    regression_metrics,
    scaffold_split,
    train_model,
)


# --- feature matrix -------------------------------------------------------

def test_molecule_features_global_and_atomic_aggregation():
    ds = [
        Descriptor("homo_energy", "global", -6.0),
        Descriptor("mulliken_charge", "atomic", -0.4, atom_index=0),
        Descriptor("mulliken_charge", "atomic", 0.2, atom_index=1),
        Descriptor("mulliken_charge", "atomic", 0.2, atom_index=2),
    ]
    feats = molecule_features(ds)
    assert feats["homo_energy"] == -6.0
    assert feats["mulliken_charge_min"] == -0.4
    assert feats["mulliken_charge_max"] == 0.2
    assert feats["mulliken_charge_mean"] == pytest.approx(0.0)


def test_build_feature_matrix_aligns_and_imputes():
    mols = [
        ("m1", [Descriptor("a", "global", 1.0), Descriptor("b", "global", 2.0)]),
        ("m2", [Descriptor("a", "global", 3.0)]),                 # missing 'b'
    ]
    fm = build_feature_matrix(mols)
    assert fm.feature_names == ["a", "b"]
    assert fm.molecule_ids == ["m1", "m2"]
    # m2's missing 'b' imputed with column mean (only 2.0 present) -> 2.0
    assert fm.X[1, fm.feature_names.index("b")] == pytest.approx(2.0)
    assert not np.isnan(fm.X).any()


# --- scaffold split -------------------------------------------------------

def test_scaffold_split_no_leakage():
    # two benzene analogues + two pyridine analogues + one aliphatic
    smiles = ["c1ccccc1C", "c1ccccc1CC", "c1ccncc1C", "c1ccncc1CC", "CCCCO"]
    train, val, test = scaffold_split(smiles, 0.6, 0.2, 0.2)
    all_idx = sorted(train + val + test)
    assert all_idx == list(range(len(smiles)))       # partition, nothing lost/dup
    assert not (set(train) & set(test))              # disjoint

    from autoqchem_plus.model import bemis_murcko_scaffold
    scaf = [bemis_murcko_scaffold(s) for s in smiles]
    # no scaffold present in both train and test
    train_scaf = {scaf[i] for i in train}
    test_scaf = {scaf[i] for i in test}
    assert not (train_scaf & test_scaf)


# --- ensemble + UQ --------------------------------------------------------

def _linear_dataset(n=80, p=5, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    w = rng.normal(size=p)
    y = X @ w + 0.05 * rng.normal(size=n)
    return X, y, w


def test_ensemble_fits_linear_signal():
    X, y, _ = _linear_dataset()
    model = BootstrapEnsembleRegressor(n_estimators=30, alpha=0.1, seed=0).fit(X, y)
    mean, std = model.predict(X)
    assert regression_metrics(y, mean)["r2"] > 0.9
    assert np.all(std >= 0)


def test_ensemble_is_deterministic():
    X, y, _ = _linear_dataset()
    m1 = BootstrapEnsembleRegressor(seed=42).fit(X, y).predict(X, return_std=False)
    m2 = BootstrapEnsembleRegressor(seed=42).fit(X, y).predict(X, return_std=False)
    assert np.allclose(m1, m2)


def test_ensemble_uncertainty_grows_out_of_distribution():
    X, y, _ = _linear_dataset(p=3)
    model = BootstrapEnsembleRegressor(n_estimators=40, alpha=0.1, seed=0).fit(X, y)
    _, std_in = model.predict(X)
    _, std_out = model.predict(np.full((1, 3), 25.0))    # far outside training range
    assert std_out[0] > std_in.mean()


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        BootstrapEnsembleRegressor().predict(np.zeros((1, 3)))


# --- metrics --------------------------------------------------------------

def test_regression_metrics_perfect_and_constant():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert m["mae"] == 0.0 and m["r2"] == pytest.approx(1.0)
    m2 = regression_metrics([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert m2["r2"] is None            # constant target -> R2 undefined


def test_interval_coverage():
    yt = np.array([0.0, 0.0, 0.0, 10.0])
    yp = np.array([0.0, 0.0, 0.0, 0.0])
    ys = np.array([1.0, 1.0, 1.0, 1.0])
    # 3 of 4 within +/-1.96; the 10.0 outlier is not
    assert interval_coverage(yt, yp, ys) == pytest.approx(0.75)


# --- registry -------------------------------------------------------------

def test_registry_versioning():
    reg = InMemoryModelRegistry()
    reg.register(ModelRecord("yield:dft", 1, "yield", "dft", ["a"], "hash1"))
    assert reg.next_version("yield:dft") == 2
    reg.register(ModelRecord("yield:dft", 2, "yield", "dft", ["a", "b"], "hash2"))
    assert reg.latest("yield:dft").version == 2
    assert reg.get("yield:dft", 1).dataset_hash == "hash1"
    assert reg.next_version("brand:new") == 1


def test_dataset_hash_stable_and_sensitive():
    X = np.arange(12, dtype=float).reshape(4, 3)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert dataset_hash(X, y) == dataset_hash(X.copy(), y.copy())
    assert dataset_hash(X, y) != dataset_hash(X, y + 1)


# --- full pipeline + downstream DFT-vs-MLIP test --------------------------

def _dataset_with_scaffolds(n_per=8):
    # build several scaffold families so the split has train & test
    cores = ["c1ccccc1", "c1ccncc1", "c1ccsc1", "C1CCCCC1", "c1ccoc1"]
    smiles, rows = [], []
    rng = np.random.default_rng(3)
    for c in cores:
        for k in range(n_per):
            smiles.append(c + "C" * (k + 1))
            rows.append(rng.normal(size=4))
    X = np.vstack(rows)
    w = rng.normal(size=4)
    y = X @ w + 0.05 * rng.normal(size=len(smiles))
    return X, y, smiles


def test_train_model_end_to_end_has_test_metrics():
    X, y, smiles = _dataset_with_scaffolds()
    tm = train_model(X, y, smiles, target="yield", feature_source="dft",
                     feature_names=["f0", "f1", "f2", "f3"], seed=0)
    assert tm.record.target == "yield"
    assert tm.record.split == "scaffold"
    assert tm.test_idx and "rmse" in tm.record.metrics
    assert "interval_coverage_95" in tm.record.metrics
    assert not (set(tm.train_idx) & set(tm.test_idx))


def test_compare_feature_sources_reports_both():
    X, y, smiles = _dataset_with_scaffolds()
    X_mlip = X + 0.02 * np.random.default_rng(9).normal(size=X.shape)  # slightly noisier
    out = compare_feature_sources(
        X, X_mlip, y, smiles, target="yield",
        dft_feature_names=["f0", "f1", "f2", "f3"],
        mlip_feature_names=["f0", "f1", "f2", "f3"],
    )
    assert "dft" in out and "mlip" in out
    assert out["rmse_gap_mlip_minus_dft"] is not None


def test_ensemble_does_not_explode_out_of_distribution():
    """p>n / near-constant-in-fold features must not extrapolate to absurd values
    (the standardized features are clipped)."""
    import numpy as np
    from autoqchem_plus.model import BootstrapEnsembleRegressor

    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 30))          # p > n
    y = 2.0 * X[:, 0]
    m = BootstrapEnsembleRegressor(alpha=1.0, seed=0).fit(X, y)
    far = np.full((1, 30), 1e6)            # wildly out-of-distribution point
    pred = m.predict(far, return_std=False)
    assert np.isfinite(pred[0]) and abs(pred[0]) < 1e3   # bounded, not exploded
