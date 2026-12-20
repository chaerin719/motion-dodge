"""동작 분류에 공통으로 사용하는 경로와 분리 기준."""
from pathlib import Path
from collections import Counter
import csv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LABELS = ["duck", "left", "right"]  # 수업 코드가 폴더를 정렬해서 매기는 순서
LENGTH, STRIDE = 30, 15


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_split(rows):
    # 같은 파일의 재사용과 참가자 혼합을 모두 막는다.
    for key in ("id", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"중복 {key} 확인 필요")
    counts = Counter((r["split"], r["label"]) for r in rows)
    expected = {(s, c): n for s, n in [("train", 4), ("val", 1), ("test", 4)]
                for c in LABELS}
    if counts != expected:
        raise ValueError(f"원본 영상 배정 확인 필요 {counts}")
    for r in rows:
        who = "A" if r["split"] == "test" else "B"
        if r["actor"] != who or Path(r["id"]).name != r["id"]:
            raise ValueError(r["id"])


def manifest():
    rows = read_csv(DATA / "split.csv")
    check_split(rows)
    return rows


def keypoint_path(row):
    return DATA / "keypoints" / row["split"] / (row["id"] + ".npz")

