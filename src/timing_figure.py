"""시점 실험의 CSV를 읽고 발표 자료에서 확대할 수 있는 SVG를 만든다."""
from common import RESULTS, read_csv

OUT = RESULTS / "timing"
INK, TEAL, ORANGE, GRAY = "#172F48", "#00756B", "#B54523", "#495E73"
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="696" viewBox="0 0 1440 696">',
       '<title>구간을 고르는 방법과 영상 길이에 따른 왼쪽 피하기 오분류</title>',
       '<g font-family="Malgun Gothic, Apple SD Gothic Neo, sans-serif">']


def box(x, y, w, h, fill):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')


def text(x, y, label, size=20, color=INK, weight=400, align="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
               f'text-anchor="{align}" fill="{color}">{label}</text>')


def format_pct(row, label):
    return f'{100 * float(row[label]):.1f}%'


def draw_scores():
    scores = {(r["case"], r["rule"]): r for r in read_csv(OUT / "summary.csv")}
    text(40, 154, "01   조건별 정답 횟수", 25, TEAL, 700)
    box(40, 178, 680, 52, "#E9F0F5")
    text(56, 211, "입력 조건", 19, INK, 700)
    rules = [("first", "첫 구간"), ("mean", "전체 평균"), ("motion", "가중평균"), ("last", "마지막 구간")]
    cases = [("original", "원본"), ("wait15", "앞에 15장 추가"), ("wait30", "앞에 30장 추가"),
             ("end15", "끝 15장 제외")]
    for j, (_, title) in enumerate(rules):
        text(270 + j*124, 211, title, 19, INK, 700, "middle")
    for i, (case, title) in enumerate(cases):
        y = 231 + i*69
        box(40, y, 680, 68, "#F5F8FA" if i % 2 else "#FFFFFF")
        text(56, y+41, title, 19, INK, 700)
        for j, (rule, _) in enumerate(rules):
            r = scores[case, rule]
            shade = TEAL if rule == "mean" else INK
            if rule == "last" and case in ("original", "end15"):
                box(581, y, 139, 68, "#FCEDE6")
                shade = ORANGE
            text(270 + j*124, y+42, r["correct"] + "/" + r["trials"], 23, shade, 700, "middle")
    text(40, 537, "앞에 추가한 장면은 처음 5프레임의 평균 자세를 반복한 모의 조건이다.", 18, GRAY)
    text(40, 570, "마지막 구간은 15프레임 간격으로 만든 마지막 30프레임 묶음이다.", 18, GRAY)


def draw_error():
    # 원본에서 단순 평균으로 틀린 한 사례를 고른 뒤 동일한 영상·시드끼리만 비교한다.
    original = [r for r in read_csv(OUT / "videos.csv") if r["case"] == "original"]
    errors = [r for r in original if r["rule"] == "mean" and r["true"] != r["pred"]]
    assert len(errors) == 1 and errors[0]["true"] == "left"
    case = errors[0]
    rows = {r["rule"]: r for r in original if (r["id"], r["seed"]) == (case["id"], case["seed"])}
    text(772, 154, "02   실제 동작은 왼쪽 피하기", 25, TEAL, 700)
    labels = [("left", "왼쪽", TEAL), ("right", "오른쪽", ORANGE), ("duck", "몸 낮추기", "#CBD6DF")]
    for j, (_, title, color) in enumerate(labels):
        x = 772 + j*126
        box(x, 193, 18, 18, color)
        text(x+26, 209, title, 18, GRAY)
    text(1400, 209, "예측 확률", 18, GRAY, 400, "end")
    for i, (rule, name) in enumerate([("first", "0~29번"), ("last", "15~44번"),
                                       ("mean", "전체 평균"), ("motion", "가중평균")]):
        y = 243 + i*69
        text(772, y+28, name, 20, INK, 700)
        r = rows[rule]
        x = 890
        for label, _, color in labels:
            width = 510 * float(r[label])
            box(x, y, width, 42, color)
            if width > 75:
                text(x + width/2, y+28, format_pct(r, label), 20, "#FFFFFF", 700, "middle")
            x += width
    text(772, 537, f'원본 {case["id"]}   /   초기값 {case["seed"]}   /   프레임 번호는 0부터 시작', 17, GRAY)
    text(772, 570, "가중평균은 화면 속 골반의 가로·세로 이동 범위가 큰 구간을 더 반영한다.", 17, GRAY)


def main():
    box(0, 0, 1440, 696, "white")
    text(40, 55, "동작을 어느 구간에서 판정하느냐에 따라 결과가 달라졌다", 34, INK, 700)
    text(40, 95, "참가자 B의 15편을 5겹 교차검증으로 3회 반복했다. 조건별 45회 판정에는 같은 영상이 세 번씩 포함된다.", 21, GRAY)
    box(746, 134, 1, 448, "#CFDAE2")
    draw_scores()
    draw_error()
    box(40, 605, 1360, 66, "#E9F6F2")
    text(62, 646, "마지막 구간만 쓰면 원본은 모두 맞혔지만, 끝을 약 0.5초 줄이자 같은 왼쪽 영상에서 두 번 틀렸다.", 23, TEAL, 700)
    svg.append("</g></svg>")
    (OUT / "timing.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    main()
