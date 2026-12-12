"""Download shade catalogs and the MediaPipe face model into data/ and models/."""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TT = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2021/2021-03-30/"
FILES = {
    ROOT / "data/allShades.csv": [TT + "allShades.csv"],
    ROOT / "data/pudding2018_shades.csv": [
        "https://raw.githubusercontent.com/the-pudding/data/master/makeup-shades/shades.csv"],
    ROOT / "models/face_landmarker.task": [
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task"],
}

for dest, urls in FILES.items():
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print("have", dest.relative_to(ROOT)); continue
    for url in urls:
        try:
            urllib.request.urlretrieve(url, dest)
            print("got ", dest.relative_to(ROOT)); break
        except Exception as e:
            print("fail", url, e, file=sys.stderr)
    else:
        sys.exit(f"could not download {dest.name}")
