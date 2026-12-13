import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api import app
from src.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_preprocessor


def test_pipeline_fit_and_probability_bounds():
    rng = np.random.default_rng(42)
    n = 60
    data = {col: rng.uniform(10, 100, size=n) for col in NUMERIC_FEATURES}
    for col in CATEGORICAL_FEATURES:
        data[col] = rng.choice(["A", "B"], size=n)
    X = pd.DataFrame(data)[ALL_FEATURES]
    y = pd.Series(rng.integers(0, 2, size=n))

    pipe = Pipeline(steps=[("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=200))])
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:, 1]
    assert probs.shape == (n,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_api_rejects_missing_api_key(monkeypatch):
    monkeypatch.setenv("FLEET_API_KEY", "test-secret")
    client = TestClient(app)
    resp = client.post("/predict", json={"records": []})
    assert resp.status_code == 401