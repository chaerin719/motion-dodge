"""저장 모델을 다시 열어서 B 검증 3편의 영상별 확률을 대조한다."""
import numpy as np
import torch
from common import ROOT, RESULTS, LABELS, read_csv
from dataset import make_clips
from train import ActionMLP, development_rows, predict

torch.set_num_threads(1)
rows = [r for r in development_rows() if r["split"] == "val"]
assert len(rows) == 3 and all(r["actor"] == "B" for r in rows)
summary = read_csv(RESULTS / "summary.csv")
for result in summary:
    name = result["feature"] + "_" + result["seed"]
    checkpoint = torch.load(ROOT / "checkpoints" / (name+".pt"), map_location="cpu", weights_only=True)
    assert checkpoint["labels"] == LABELS
    model = ActionMLP(checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    clips = make_clips(rows, checkpoint["feature"])
    restored, _ = predict(model, clips)
    saved = read_csv(RESULTS / "main" / name / "videos.csv")
    assert len(saved) == len(restored) == 3
    for original, new in zip(saved, restored):
        assert original["id"] == new["id"] and original["pred"] == new["pred"]
        np.testing.assert_allclose([float(original[k]) for k in LABELS],
                                   [new[k] for k in LABELS], atol=1e-6, rtol=0)
print("검증 통과", len(summary), "개 체크포인트,", len(summary)*3, "건의 확률과 라벨 일치")

