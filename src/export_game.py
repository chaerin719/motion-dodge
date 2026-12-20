"""게임용 가중치와 관절 구간을 내보낸다. 영상은 선택적으로 저장소 밖에서 변환한다."""
import argparse
import base64
import json
import subprocess
from common import ROOT, LABELS, LENGTH
from dataset import load_clip, make_clips
from evaluate import test_rows, load_model, OUT
from final_model import FINAL, digest


def encode(arr):
    return base64.b64encode(arr.astype("<f4").tobytes()).decode("ascii")


def convert(row):
    source = ROOT.parent / "촬영본_20261215" / "videos" / (row["id"] + ".mp4")
    assert digest(source) == row["sha256"]
    path = ROOT.parent / "game-clips" / source.name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(source), "-an",
                        "-vf", "scale=540:960", "-c:v", "libx264", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True)


def export(videos):
    assert (OUT / "evaluated-lock.json").read_bytes() == (FINAL / "lock.json").read_bytes()
    rows = test_rows()
    models = {}
    for key in ("both", "base"):
        model = load_model(key)
        models[key] = [encode(p.detach().numpy()) for p in model.parameters()]
    clips = []
    for row, clip in zip(rows, make_clips(rows, "both")):
        _, screen, _, fps = load_clip(row)
        if videos:
            convert(row)
        # 목표와 입력을 분리한다. 정답은 맵을 만들 때만, 포즈는 그림을 그릴 때 쓴다.
        clips.append(dict(id=clip["id"], target=row["label"], fps=fps,
                          points=(screen * 10000).round().astype(int).tolist(),
                          input=encode(clip["x"])))
    path = ROOT / "game" / "data.js"
    path.parent.mkdir(exist_ok=True)
    data = dict(models=models, labels=LABELS, frames=LENGTH, clips=clips)
    path.write_text("window.motion=" + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(path, len(clips), path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", action="store_true")
    export(parser.parse_args().videos)

