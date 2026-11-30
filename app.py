import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

app = Flask(__name__)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def buat_data_contoh():
    """Dataset contoh. GANTI dengan dataset asli (CSV, kolom terakhir = target)."""
    rng = np.random.default_rng(42)
    slr_path = os.path.join(DATA_DIR, "slr.csv")
    if not os.path.exists(slr_path):
        x = rng.uniform(1, 10, 80)
        y = 40 + 5.5 * x + rng.normal(0, 4, 80)
        pd.DataFrame({"jam_belajar": x.round(1), "nilai_ujian": y.round(1)}).to_csv(slr_path, index=False)
    mlr_path = os.path.join(DATA_DIR, "mlr.csv")
    if not os.path.exists(mlr_path):
        luas = rng.uniform(30, 200, 150)
        kamar = rng.integers(1, 6, 150)
        usia = rng.uniform(0, 30, 150)
        harga = 150 + 9 * luas + 60 * kamar - 8 * usia + rng.normal(0, 80, 150)
        pd.DataFrame({
            "luas_m2": luas.round(0), "kamar": kamar, "usia_tahun": usia.round(0),
            "harga_juta": harga.round(0),
        }).to_csv(mlr_path, index=False)


def latih(nama_file):
    df = pd.read_csv(os.path.join(DATA_DIR, nama_file))
    fitur, target = list(df.columns[:-1]), df.columns[-1]
    X, y = df[fitur], df[target]
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    return {
        "df": df, "fitur": fitur, "target": target, "model": model, "pred": pred,
        "metrik": {
            "r2": round(r2_score(y, pred), 4),
            "mae": round(mean_absolute_error(y, pred), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 2),
            "intercept": round(float(model.intercept_), 3),
            "koef": {f: round(float(c), 3) for f, c in zip(fitur, model.coef_)},
        },
    }


buat_data_contoh()
SLR = latih("slr.csv")
MLR = latih("mlr.csv")


@app.route("/")
def index():
    garis = sorted(zip(SLR["df"][SLR["fitur"][0]], SLR["pred"]))
    return render_template(
        "index.html",
        slr=SLR, mlr=MLR,
        slr_titik=[{"x": float(a), "y": float(b)} for a, b in zip(SLR["df"][SLR["fitur"][0]], SLR["df"][SLR["target"]])],
        slr_garis=[{"x": float(a), "y": float(b)} for a, b in garis],
        mlr_titik=[{"x": float(a), "y": float(b)} for a, b in zip(MLR["df"][MLR["target"]], MLR["pred"])],
    )


@app.post("/api/predict/<jenis>")
def predict(jenis):
    ctx = {"slr": SLR, "mlr": MLR}.get(jenis)
    if ctx is None:
        return jsonify(error="Jenis model tidak dikenal"), 404
    try:
        data = request.get_json()
        nilai = [float(data[f]) for f in ctx["fitur"]]
    except (TypeError, KeyError, ValueError):
        return jsonify(error="Isi semua kolom dengan angka"), 400
    hasil = ctx["model"].predict(pd.DataFrame([nilai], columns=ctx["fitur"]))[0]
    return jsonify(hasil=round(float(hasil), 2))


if __name__ == "__main__":
    app.run(debug=True)
