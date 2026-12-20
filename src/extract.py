"""개인 원본이 있을 때만 사용. 수업 P1의 BlazePose 설정으로 3D와 화면 좌표를 저장한다."""
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import mediapipe as mp
from common import ROOT, DATA, read_csv, write_csv, check_split, keypoint_path


def make_manifest(folder):
    rows = []
    for row in read_csv(folder / "video-map.csv"):
        name = row["filename"]
        if Path(name).name != name or not name.endswith(".mp4"):
            raise ValueError(name)
        digest = hashlib.sha256((folder / "videos" / name).read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError("원본 확인 필요 " + name)
        rows.append(dict(id=Path(name).stem, actor=row["actor"], label=row["label"],
                         clothing=row["clothing"], take=row["take"],
                         split=row["suggested_split"], frames=int(row["frames"]),
                         rotation=int(float(row["rotation"])), sha256=digest))
    check_split(rows)
    write_csv(DATA / "split.csv", rows)
    return rows


def extract_one(folder, row):
    path = folder / "videos" / (row["id"] + ".mp4")
    dest = keypoint_path(row)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        with np.load(dest) as previous:
            if previous["sha256"].item() == row["sha256"] and len(previous["xyz"]) == row["frames"]:
                return row["id"] + " 기존 추출 파일 확인"
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    # 세로 촬영본의 회전 정보를 정확히 한 번 적용한다.
    turns = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    rotation = row["rotation"] % 360
    xyz, screen, visibility = [], [], []
    # 이전 영상의 추적 상태가 다음 영상으로 넘어가지 않게 매번 초기화한다.
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
            smooth_landmarks=True, enable_segmentation=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if rotation:
                frame = cv2.rotate(frame, turns[rotation])
            if frame.shape[0] <= frame.shape[1]:
                raise ValueError(f"세로 방향 확인 필요 {path}")
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.pose_world_landmarks and result.pose_landmarks:
                world = result.pose_world_landmarks.landmark
                xyz.append([[p.x, -p.y, p.z] for p in world])  # 수업과 동일하게 Y축을 위로
                screen.append([[p.x, p.y] for p in result.pose_landmarks.landmark])
                visibility.append([p.visibility for p in world])
            else:
                # 프레임을 없애면 움직임이 순간적으로 이어지므로 결측 위치를 남긴다.
                xyz.append(np.full((33, 3), np.nan))
                screen.append(np.full((33, 2), np.nan))
                visibility.append(np.full(33, np.nan))
    cap.release()
    if len(xyz) != row["frames"]:
        raise ValueError(f"{path.name} 프레임 수 확인 필요 {len(xyz)}")
    xyz = np.asarray(xyz, dtype=np.float32)
    np.savez_compressed(dest, xyz=xyz, screen=np.asarray(screen, np.float32),
                        visibility=np.asarray(visibility, np.float32),
                        fps=fps, sha256=row["sha256"], frame=np.arange(len(xyz)))
    return f"{row['id']} {np.isfinite(xyz).all(axis=(1, 2)).sum()}/{len(xyz)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT.parent / "촬영본_20261215")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = make_manifest(args.source)
    rows.sort(key=lambda r: r["split"] == "test")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for status in pool.map(lambda row: extract_one(args.source, row), rows):
            print(status, flush=True)

