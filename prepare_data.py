"""Prepare notebook inputs without overwriting an existing dataset."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
RAW = HERE / "water_potability.csv"
PREPARED = HERE / "train_preprocessed.csv"
SOURCE = "https://api.kaggle.com/v1/datasets/download/adityakadiwal/water-potability"
DIGEST = "904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]


def download_raw():
    try:
        with urlopen(SOURCE, timeout=120) as response:
            archive = response.read()
        with ZipFile(BytesIO(archive)) as bundle:
            csv = bundle.read(RAW.name)
    except (OSError, BadZipFile, KeyError) as exc:
        raise SystemExit(
            "Could not retrieve the CSV. Download Water Quality from Kaggle "
            "using the README link, extract water_potability.csv here and retry."
        ) from exc
    if sha256(csv).hexdigest() != DIGEST:
        raise SystemExit("The dataset has changed. Check the source and supply a local CSV.")
    with RAW.open("xb") as stream:
        stream.write(csv)


def prepare():
    if not RAW.exists():
        download_raw()
    frame = pd.read_csv(RAW)
    if set(frame.columns) != set(FEATURES + ["Potability"]):
        raise SystemExit("Unexpected water_potability.csv columns. See the README.")
    if not frame["Potability"].isin([0, 1]).all() or frame["Potability"].nunique() != 2:
        raise SystemExit("Potability must contain both classes, 0 and 1, without missing labels.")
    print(f"Loaded {len(frame)} rows from {RAW.name}.")
    if PREPARED.exists():
        print(f"Keeping the existing {PREPARED.name}.")
        return

    # The five scikit-learn notebooks all use this split. Keep row order so
    # that the same records are held out when each notebook splits again.
    features, labels = frame[FEATURES], frame["Potability"]
    train, _ = train_test_split(features, test_size=0.2, random_state=42, stratify=labels)
    transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    transform.fit(train)
    replacement = pd.DataFrame(transform.transform(features), columns=FEATURES)
    replacement["Potability"] = labels
    replacement.to_csv(PREPARED, index=False, mode="x")
    print(f"Created {PREPARED.name} for a new run. The semester scores may differ.")


if __name__ == "__main__":
    prepare()
