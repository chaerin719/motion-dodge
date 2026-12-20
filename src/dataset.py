"""원본 영상 ID를 먼저 분리한 뒤, 연속된 프레임만 30개씩 묶는다."""
import numpy as np
from common import manifest, keypoint_path, LABELS, LENGTH, STRIDE, RESULTS, write_csv


def load_clip(row):
    with np.load(keypoint_path(row), allow_pickle=False) as f:
        if f["sha256"].item() != row["sha256"]:
            raise ValueError("키포인트 원본 불일치 " + row["id"])
        count = int(row["frames"])
        xyz, xy, vis = f["xyz"], f["screen"], f["visibility"]
        if (xyz.shape != (count, 33, 3) or xy.shape != (count, 33, 2)
                or vis.shape != (count, 33) or not np.array_equal(np.arange(count), f["frame"])):
            raise ValueError(row["id"])
        return xyz, xy, vis, float(f["fps"])


def valid_and_starts(xyz, xy):
    valid = np.isfinite(xyz).all(axis=(1, 2)) & np.isfinite(xy).all(axis=(1, 2))
    starts = [s for s in range(0, len(valid) - LENGTH + 1, STRIDE)
              if valid[s:s+LENGTH].all()]
    return valid, starts


def quality_report():
    records = []
    for row in manifest():
        xyz, xy, vis, fps = load_clip(row)
        valid, starts = valid_and_starts(xyz, xy)
        # 발목 27,28과 발끝 31,32의 추정 위치가 한 곳이라도 화면 밖이면 표시한다.
        feet = xy[:, [27, 28, 31, 32]]
        outside = ((feet < 0) | (feet > 1)).any(axis=(1, 2))
        run, longest = 0, 0
        for ok in valid:
            run = run + 1 if ok else 0
            longest = max(longest, run)
        records.append(dict(id=row["id"], split=row["split"], label=row["label"],
                            frames=len(xyz), fps=round(fps, 3), detected=int(valid.sum()),
                            missed=int((~valid).sum()), longest=longest, windows=len(starts),
                            foot_outside=int((valid & outside).sum()),
                            ankle_visibility=round(float(np.nanmean(vis[:, 27:29])), 4),
                            missed_frames=" ".join(map(str, np.flatnonzero(~valid)))))
    write_csv(RESULTS / "quality.csv", records)
    for split in ("train", "val", "test"):
        group = [r for r in records if r["split"] == split]
        print(split, len(group), {k:sum(r[k] for r in group)
                                for k in ["frames","detected","missed","windows","foot_outside"]})
    for r in records:
        if r["missed"] or r["foot_outside"] or r["windows"] == 0:
            print(r["id"], "missed", r["missed"], "outside", r["foot_outside"], "windows", r["windows"])
    if any(r["windows"] == 0 for r in records):
        raise ValueError("사용할 구간이 없는 영상이 있다. 촬영본 검토 필요")


def make_clips(rows, feature="base"):
    clips = []
    for row in rows:
        xyz, xy, _, _ = load_clip(row)
        valid, starts = valid_and_starts(xyz, xy)
        if not starts:
            raise ValueError("30프레임 미확보 " + row["id"])
        values = xyz.reshape(len(xyz), 99)
        if feature not in ("base", "ankle", "hip", "both"):
            raise ValueError(feature)
        if feature in ("hip", "both"):
            # 화면 폭을 1로 놓고 처음 5프레임에 비해 골반이 얼마나 옆으로 이동했는지 구한다.
            if not valid[:5].all():
                raise ValueError("시작 위치 확인 필요 " + row["id"])
            pelvis = xy[:, [23, 24], 0].mean(axis=1)
            shift = pelvis - pelvis[:5].mean()
            values = np.column_stack((values, shift))
        windows = np.stack([values[s:s+LENGTH] for s in starts])
        if feature in ("ankle", "both"):
            # 각 구간 안에서 골반을 기준으로 두 발목의 좌우 위치 변화를 구한다.
            pelvis_x = xyz[:, [23, 24], 0].mean(axis=1, keepdims=True)
            relative = xyz[:, [27, 28], 0] - pelvis_x
            ankles = np.stack([relative[s:s+LENGTH] for s in starts])
            delta = np.diff(ankles, axis=1, prepend=ankles[:, :1])
            windows = np.concatenate((windows, delta), axis=2)
        if not np.isfinite(windows).all():
            raise ValueError(row["id"])
        clips.append(dict(id=row["id"], x=windows, starts=starts,
                          y=LABELS.index(row["label"])))
    return clips


if __name__ == "__main__":
    quality_report()

