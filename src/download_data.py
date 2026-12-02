"""Download the NASA JPL SMAP/MSL telemetry (Kaggle mirror of the telemanom release).

The original S3 bucket (s3-us-west-2.amazonaws.com/telemanom/data.zip) now returns 403.
Only the raw train/test .npy files and labeled_anomalies.csv are extracted; JPL's
pretrained models and their saved predictions in the archive are deliberately skipped.
"""
import urllib.request
import zipfile

from config import DATA_DIR

URL = "https://www.kaggle.com/api/v1/datasets/download/patrickfleith/nasa-anomaly-detection-dataset-smap-msl"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zpath = DATA_DIR / "archive.zip"
    if not zpath.exists():
        print("downloading ~86 MB ...")
        urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        keep = [n for n in z.namelist()
                if n == "labeled_anomalies.csv"
                or n.startswith(("data/data/train/", "data/data/test/"))]
        z.extractall(DATA_DIR, members=keep)
    print(f"extracted {len(keep)} files to {DATA_DIR}")


if __name__ == "__main__":
    main()
