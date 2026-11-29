#!/usr/bin/env python3
"""Build the README figures (SVG, English and Turkish) from the distributed evidence files.

Every number drawn is read from
  makale_workspace/sasrec-protokol-etkisi/evidence/merdiven.csv      (protocol ladder, MRD-/ORN- ids)
  makale_workspace/sasrec-protokol-etkisi/evidence/evidence.json     (FRK-, H02- ids)
  makale_workspace/sasrec-protokol-etkisi/figures/data/fig_altgrup_isi*.dat (subgroup ratios)
and nothing is typed in by hand. Standard library only.

    python -I tools/make_readme_figures.py            # writes docs/figures/{en,tr}/*.svg
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "makale_workspace/sasrec-protokol-etkisi/evidence"
FIGDATA = ROOT / "makale_workspace/sasrec-protokol-etkisi/figures/data"
OUT = ROOT / "docs/figures"

# ---------------------------------------------------------------- data
LADDER = list(csv.DictReader(open(EV / "merdiven.csv", encoding="utf-8")))
EVID = {k["id"]: k for k in json.load(open(EV / "evidence.json", encoding="utf-8"))["kayitlar"]}

PROTOCOLS = ["full", "maskeli", "pop100", "uni100"]
ARMS = ["ebeveyn (T4, L=50)", "L50 (A100)", "L200 (A100)"]


def ladder(arm, protocol, split, metric="ndcg@10"):
    for r in LADDER:
        if (r["kol"], r["protokol"], r["bolum"], r["metrik"]) == (arm, protocol, split, metric):
            return {
                "mean": float(r["ort"]),
                "std": float(r["std_ddof1"]),
                "seeds": [float(r["s42"]), float(r["s1234"]), float(r["s2020"])],
                "ratio": float(r["oran_vs_full_ort"]),
            }
    raise KeyError((arm, protocol, split, metric))


def ev(i):
    return float(EVID[i]["deger"])


def p2_users():
    """Evaluated users of the P2 split (validation, test), from the generated article table."""
    tex = (EV / "tables/tab_h02.tex").read_text(encoding="utf-8")
    m = re.search(r"kullanıcı / örnek & ([0-9,]+) / [0-9,]+ & ([0-9,]+) / [0-9,]+", tex)
    nt = int(m.group(2).replace(",", ""))
    assert nt == int(ev("H02-238")), "P2 test user count disagrees with evidence.json"
    return m.group(1), m.group(2)


def subgroup_ratios():
    """Return [(row, n, full_value, pop100_ratio, uni100_ratio)] from the heat-map data of the article."""
    ratios = {}
    for line in open(FIGDATA / "fig_altgrup_isi.dat", encoding="utf-8").read().splitlines()[1:]:
        c, r, _z, lbl = line.split(" ", 3)
        ratios[(int(c), int(r))] = float(re.search(r"([0-9.]+)\}$", lbl).group(1))
    rows = {}
    for line in open(FIGDATA / "fig_altgrup_isi_etiket.dat", encoding="utf-8").read().splitlines()[1:]:
        r, lbl = line.split(" ", 1)
        m = re.search(r"\(\$n\$=([0-9{},]+); ([0-9.]+)\)\}$", lbl)
        rows[int(r)] = (int(m.group(1).replace("{,}", "")), float(m.group(2)))
    return {r: (rows[r][0], rows[r][1], ratios[(1, r)], ratios[(2, r)]) for r in rows}


# ---------------------------------------------------------------- text
T = {
    "en": {
        "proto": {"full": "Full ranking", "maskeli": "Full, history masked",
                  "pop100": "100 popularity negatives", "uni100": "100 uniform negatives"},
        "proto_short": {"full": "full", "maskeli": "masked", "pop100": "pop100", "uni100": "uni100"},
        "arms": ["Parent (T4, L = 50)", "L50 (A100)", "L200 (A100)"],
        "hero_title": "Same checkpoints, four protocols: test NDCG@10",
        "hero_sub": "SASRec · RecBole 1.2.1 · MovieLens-1M · mean of 3 seeds (dots = seeds)",
        "scale_title": "Same y-axis",
        "scale_proto": ["Protocol choice", "full → uni100"],
        "scale_model": ["Model change", "L 50 → 200"],
        "times": "≈{k}× larger",
        "ref": "reference",
        "arms_title": "Three independently trained arms, test NDCG@10 (mean ± std, 3 seeds)",
        "arms_note": "Within a protocol the arms differ by at most {arm:.4f}; across protocols the same arm moves by up to {proto:.4f}.",
        "sub_title": "Inflation is not uniform: sampled / full NDCG@10 by subgroup",
        "sub_sub": "Parent arm, validation, mean of 3 seeds · exploratory analysis",
        "sub_rows": {0: "All users", 1: "Target: head item", 3: "Target: tail item",
                     4: "History ≤ 50 items", 8: "History 401+ items", 9: "float32 ties with history: 0",
                     11: "float32 ties with history: 3–9", 17: "Last history item → target > 30 d",
                     22: "Target dated 2002–03"},
        "sub_axis": "ratio to full-ranking NDCG@10",
        "split_title": "Another split: P1 leave-one-out vs P2 global temporal 8:1:1",
        "split_sub": "Full-ranking NDCG@10 · P2 retrained on its own split · evaluated users: P1 6,040; P2 {nv} (val) / {nt} (test) · 3 seeds",
        "split_series": ["P1 leave-one-out", "P2 temporal, sample mean", "P2 temporal, user mean"],
        "split_groups": ["Validation", "Test"],
    },
    "tr": {
        "proto": {"full": "Tam sıralama", "maskeli": "Tam, geçmiş maskeli",
                  "pop100": "100 popüler negatif", "uni100": "100 rastgele negatif"},
        "proto_short": {"full": "full", "maskeli": "maskeli", "pop100": "pop100", "uni100": "uni100"},
        "arms": ["Ebeveyn (T4, L = 50)", "L50 (A100)", "L200 (A100)"],
        "hero_title": "Aynı ağırlıklar, dört protokol: test NDCG@10",
        "hero_sub": "SASRec · RecBole 1.2.1 · MovieLens-1M · 3 seed ortalaması (noktalar = seed'ler)",
        "scale_title": "Aynı y ekseni",
        "scale_proto": ["Protokol seçimi", "full → uni100"],
        "scale_model": ["Model değişikliği", "L 50 → 200"],
        "times": "≈{k} kat büyük",
        "ref": "referans",
        "arms_title": "Bağımsız eğitilmiş üç kol, test NDCG@10 (ort. ± std, 3 seed)",
        "arms_note": "Aynı protokolde kollar en fazla {arm:.4f} ayrışıyor; aynı kolun değeri protokoller arasında en fazla {proto:.4f} değişiyor.",
        "sub_title": "Şişme her grupta aynı değil: alt gruplara göre örneklenmiş / tam NDCG@10",
        "sub_sub": "Ebeveyn kol, doğrulama, 3 seed ortalaması · keşifsel analiz",
        "sub_rows": {0: "Tüm kullanıcılar", 1: "Hedef: popüler (head) öğe", 3: "Hedef: nadir (tail) öğe",
                     4: "Geçmiş ≤ 50 öğe", 8: "Geçmiş 401+ öğe", 9: "Geçmişle float32 zaman bağı: 0",
                     11: "Geçmişle float32 zaman bağı: 3–9", 17: "Son geçmiş öğesi → hedef > 30 gün",
                     22: "Hedef tarihi 2002–03"},
        "sub_axis": "tam sıralama NDCG@10'una oran",
        "split_title": "Başka bir bölme: P1 leave-one-out ve P2 global zamansal 8:1:1",
        "split_sub": "Tam sıralama NDCG@10 · P2 kendi bölmesinde yeniden eğitildi · değerlendirilen kullanıcı: P1 6,040; P2 {nv} (doğ.) / {nt} (test) · 3 seed",
        "split_series": ["P1 leave-one-out", "P2 zamansal, örnek ort.", "P2 zamansal, kullanıcı ort."],
        "split_groups": ["Doğrulama", "Test"],
    },
}

# ---------------------------------------------------------------- svg helpers
STYLE = """<style>
  .t{fill:#1f2328} .s{fill:#59636e} .g{stroke:#d1d9e0} .ax{stroke:#8c959f}
  .c1{fill:#2a78d6} .c2{fill:#eb6834} .c3{fill:#1baf7a} .k1{stroke:#2a78d6} .k2{stroke:#eb6834}
  .dot{fill:#ffffff;stroke:#1f2328} .wh{stroke:#1f2328}
  text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif}
  @media (prefers-color-scheme: dark){
    .t{fill:#f0f6fc} .s{fill:#9198a1} .g{stroke:#3d444d} .ax{stroke:#656c76}
    .c1{fill:#3987e5} .c2{fill:#d95926} .c3{fill:#199e70} .k1{stroke:#3987e5} .k2{stroke:#d95926}
    .dot{fill:#0d1117;stroke:#f0f6fc} .wh{stroke:#f0f6fc}
  }
</style>"""


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, cls="t", size=13, anchor="start", weight="normal"):
    w = f' font-weight="{weight}"' if weight != "normal" else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}"{w}>{esc(s)}</text>'


def bar(x, y0, w, h, cls, r=4):
    """Vertical bar from baseline y0 upward with height h, rounded only at the data end."""
    if h <= 0:
        return ""
    r = min(r, h, w / 2)
    y = y0 - h
    return (f'<path class="{cls}" d="M{x:.1f},{y0:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y0:.1f} Z"/>')


def hbar(x0, y, w, h, cls, r=4):
    """Horizontal bar from x0 rightward with length w, rounded only at the data end."""
    if w <= 0:
        return ""
    r = min(r, w, h / 2)
    x = x0 + w
    return (f'<path class="{cls}" d="M{x0:.1f},{y:.1f} H{x - r:.1f} Q{x:.1f},{y:.1f} {x:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x:.1f},{y + h:.1f} {x - r:.1f},{y + h:.1f} H{x0:.1f} Z"/>')


def svg(w, h, body, title, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="ti de">\n<title id="ti">{esc(title)}</title>\n'
            f'<desc id="de">{esc(desc)}</desc>\n{STYLE}\n' + "\n".join(b for b in body if b) + "\n</svg>\n")


def f4(v):
    return f"{v:.4f}"


# ---------------------------------------------------------------- figure 1: hero
def fig_hero(lang):
    L = T[lang]
    W, H = 900, 430
    x0, x1, yb, yt = 70, 590, 350, 95          # plot box
    vmax = 0.70
    sy = lambda v: yb - (yb - yt) * v / vmax
    body = [text(24, 34, L["hero_title"], size=19, weight="600"),
            text(24, 58, L["hero_sub"], cls="s", size=13)]
    for t in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        y = sy(t)
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" class="{"ax" if t == 0 else "g"}" stroke-width="1"/>')
        body.append(text(x0 - 8, y + 4, f"{t:.1f}", cls="s", size=12, anchor="end"))
    slot = (x1 - x0) / 4
    bw = 64
    vals = {p: ladder(ARMS[0], p, "test") for p in PROTOCOLS}
    for i, p in enumerate(PROTOCOLS):
        cx = x0 + slot * (i + 0.5)
        v = vals[p]
        body.append(bar(cx - bw / 2, yb, bw, yb - sy(v["mean"]), "c1"))
        for j, s in enumerate(v["seeds"]):
            body.append(f'<circle cx="{cx - 14 + 14 * j:.1f}" cy="{sy(s):.1f}" r="3.2" class="dot" stroke-width="1.3"/>')
        body.append(text(cx, sy(v["mean"]) - 12, f4(v["mean"]), size=15, anchor="middle", weight="600"))
        lab = L["ref"] if p == "full" else f"×{v['ratio']:.2f}"
        body.append(text(cx, sy(v["mean"]) - 30, lab, cls="s", size=13, anchor="middle"))
        words = L["proto"][p].split(", ") if ", " in L["proto"][p] else [L["proto"][p]]
        if len(words) == 1 and len(words[0]) > 16:
            parts = words[0].split(" ")
            words = [" ".join(parts[:2]), " ".join(parts[2:])]
        for k, wd in enumerate(words):
            body.append(text(cx, yb + 20 + 16 * k, wd, size=13, anchor="middle"))
    body.append(text(24, (yb + yt) / 2, "NDCG@10", cls="s", size=12, anchor="middle")
                .replace("<text", f'<text transform="rotate(-90 24 {(yb + yt) / 2:.1f})"'))

    # right panel: same scale, protocol gap vs model change
    gap = vals["uni100"]["mean"] - vals["full"]["mean"]
    dL = ev("FRK-001")                            # test, full, L200 - L50 (user-level paired)
    k = gap / abs(dL)
    px0, px1 = 640, 880
    body.append(f'<line x1="{px0 - 18}" x2="{px0 - 18}" y1="{yt - 20}" y2="{yb + 40}" class="g" stroke-width="1"/>')
    body.append(text((px0 + px1) / 2, yt - 6, L["scale_title"], cls="s", size=12, anchor="middle"))
    for t in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        y = sy(t)
        body.append(f'<line x1="{px0}" x2="{px1}" y1="{y:.1f}" y2="{y:.1f}" class="{"ax" if t == 0 else "g"}" stroke-width="1"/>')
    c1x, c2x, bw2 = px0 + 60, px0 + 180, 56
    body.append(bar(c1x - bw2 / 2, yb, bw2, yb - sy(gap), "c1"))
    body.append(text(c1x, sy(gap) - 12, f"+{gap:.4f}", size=15, anchor="middle", weight="600"))
    hm = max(yb - sy(abs(dL)), 2.0)               # at least 2 px so it stays visible
    body.append(f'<rect x="{c2x - bw2 / 2:.1f}" y="{yb - hm:.1f}" width="{bw2}" height="{hm:.1f}" class="c2"/>')
    body.append(text(c2x, yb - hm - 12, f"{dL:.4f}".replace("-", "−"), size=15, anchor="middle", weight="600"))
    # bracket with the factor
    ym = sy(gap / 2)
    body.append(f'<path d="M{c1x + bw2 / 2 + 8:.1f},{sy(gap):.1f} h10 V{yb - hm:.1f} h-10" fill="none" class="ax" stroke-width="1.2"/>')
    body.append(text(c1x + bw2 / 2 + 24, ym - 4, L["times"].format(k=round(k)), size=14, weight="600"))
    body.append(text(c1x + bw2 / 2 + 24, ym + 14, f"{gap:.4f} / {abs(dL):.4f}", cls="s", size=12))
    for cx, lines in [(c1x, L["scale_proto"]), (c2x, L["scale_model"])]:
        for kk, wd in enumerate(lines):
            body.append(text(cx, yb + 20 + 16 * kk, wd, size=13 if kk == 0 else 12,
                             cls="t" if kk == 0 else "s", anchor="middle"))
    desc = ("; ".join(f"{L['proto'][p]} {f4(vals[p]['mean'])}" for p in PROTOCOLS)
            + f"; protocol gap +{gap:.4f}; L50→L200 {dL:.4f}")
    return svg(W, H, body, L["hero_title"], desc), {"gap": gap, "dL": dL, "k": k, "vals": vals}


# ---------------------------------------------------------------- figure 2: arms
def fig_arms(lang):
    L = T[lang]
    W, H = 900, 400
    x0, x1, yb, yt = 70, 880, 330, 112
    vmax = 0.70
    sy = lambda v: yb - (yb - yt) * v / vmax
    m = {(a, p): ladder(a, p, "test")["mean"] for a in ARMS for p in PROTOCOLS}
    arm_gap = max(max(m[(a, p)] for a in ARMS) - min(m[(a, p)] for a in ARMS) for p in PROTOCOLS)
    proto_gap = max(max(m[(a, p)] for p in PROTOCOLS) - min(m[(a, p)] for p in PROTOCOLS) for a in ARMS)
    body = [text(24, 34, L["arms_title"], size=17, weight="600"),
            text(24, 56, L["arms_note"].format(arm=arm_gap, proto=proto_gap), cls="s", size=13)]
    # legend
    lx = 70
    for i, a in enumerate(L["arms"]):
        body.append(f'<rect x="{lx}" y="72" width="12" height="12" rx="2" class="c{i + 1}"/>')
        body.append(text(lx + 18, 83, a, size=13))
        lx += 34 + 7.2 * len(a)
    for t in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        y = sy(t)
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" class="{"ax" if t == 0 else "g"}" stroke-width="1"/>')
        body.append(text(x0 - 8, y + 4, f"{t:.1f}", cls="s", size=12, anchor="end"))
    slot = (x1 - x0) / 4
    bw, gapw = 40, 3
    for i, p in enumerate(PROTOCOLS):
        cx = x0 + slot * (i + 0.5)
        for j, a in enumerate(ARMS):
            v = ladder(a, p, "test")
            bx = cx + (j - (len(ARMS) - 1) / 2) * (bw + gapw) - bw / 2
            body.append(bar(bx, yb, bw, yb - sy(v["mean"]), f"c{j + 1}"))
            mx = bx + bw / 2
            y_hi, y_lo = sy(v["mean"] + v["std"]), sy(v["mean"] - v["std"])
            body.append(f'<path d="M{mx:.1f},{y_hi:.1f} V{y_lo:.1f} M{mx - 5:.1f},{y_hi:.1f} h10 M{mx - 5:.1f},{y_lo:.1f} h10" class="wh" stroke-width="1.2" fill="none"/>')
            body.append(text(mx, y_hi - 6, f"{v['mean']:.3f}", size=11, anchor="middle"))
        body.append(text(cx, yb + 20, L["proto"][p], size=13, anchor="middle"))
    desc = "; ".join(f"{p}: " + ", ".join(f"{L['arms'][j]} {f4(ladder(a, p, 'test')['mean'])}" for j, a in enumerate(ARMS))
                     for p in PROTOCOLS)
    return svg(W, H, body, L["arms_title"], desc)


# ---------------------------------------------------------------- figure 3: subgroups
SUB_ROWS = [0, 1, 3, 4, 8, 9, 11, 17, 22]


def fig_subgroups(lang):
    L = T[lang]
    sg = subgroup_ratios()
    W = 900
    rh = 34
    top = 104
    H = top + rh * len(SUB_ROWS) + 56
    x0, x1 = 300, 860
    vmax = 14
    sx = lambda v: x0 + (x1 - x0) * v / vmax
    body = [text(24, 34, L["sub_title"], size=17, weight="600"),
            text(24, 56, L["sub_sub"], cls="s", size=13)]
    lx = x0
    for i, p in enumerate(["pop100", "uni100"]):
        body.append(f'<rect x="{lx}" y="70" width="12" height="12" rx="2" class="c{i + 1}"/>')
        body.append(text(lx + 18, 81, L["proto"][p], size=13))
        lx += 220
    yb = top + rh * len(SUB_ROWS)
    for t in [0, 2, 4, 6, 8, 10, 12, 14]:
        x = sx(t)
        body.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{yb:.1f}" class="{"ax" if t == 0 else "g"}" stroke-width="1"/>')
        body.append(text(x, yb + 18, f"×{t}", cls="s", size=12, anchor="middle"))
    body.append(text((x0 + x1) / 2, yb + 40, L["sub_axis"], cls="s", size=12, anchor="middle"))
    bh = 11
    for i, r in enumerate(SUB_ROWS):
        n, full, rp, ru = sg[r]
        y = top + rh * i
        label = L["sub_rows"][r]
        body.append(text(x0 - 12, y + 13, label, size=13, anchor="end", weight="600" if r == 0 else "normal"))
        body.append(text(x0 - 12, y + 28, f"n = {n:,} · full {full:.3f}",
                         cls="s", size=11, anchor="end"))
        for j, v in enumerate([rp, ru]):
            yy = y + 4 + j * (bh + 2)
            body.append(hbar(x0, yy, sx(v) - x0, bh, f"c{j + 1}", r=3))
            body.append(text(sx(v) + 6, yy + bh - 1, f"×{v:.2f}", size=11))
    desc = "; ".join(f"{L['sub_rows'][r]}: pop100 ×{sg[r][2]:.2f}, uni100 ×{sg[r][3]:.2f}" for r in SUB_ROWS)
    return svg(W, H, body, L["sub_title"], desc), {r: sg[r] for r in SUB_ROWS}


# ---------------------------------------------------------------- figure 4: split
def fig_split(lang):
    L = T[lang]
    W, H = 900, 380
    x0, x1, yb, yt = 70, 880, 310, 100
    vmax = 0.16
    sy = lambda v: yb - (yb - yt) * v / vmax
    vals = {
        "Validation": [ev("H02-003"), ev("H02-001"), ev("H02-002")],
        "Test": [ladder(ARMS[0], "full", "test")["mean"], ev("H02-017"), ev("H02-021")],
    }
    nv, nt = p2_users()
    body = [text(24, 34, L["split_title"], size=17, weight="600"),
            text(24, 56, L["split_sub"].format(nv=nv, nt=nt), cls="s", size=12)]
    lx = 70
    for i, a in enumerate(L["split_series"]):
        body.append(f'<rect x="{lx}" y="70" width="12" height="12" rx="2" class="c{i + 1}"/>')
        body.append(text(lx + 18, 81, a, size=13))
        lx += 40 + 6.9 * len(a)
    for t in [0, 0.04, 0.08, 0.12, 0.16]:
        y = sy(t)
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" class="{"ax" if t == 0 else "g"}" stroke-width="1"/>')
        body.append(text(x0 - 8, y + 4, f"{t:.2f}", cls="s", size=12, anchor="end"))
    slot = (x1 - x0) / 2
    bw, gw = 84, 4
    for i, key in enumerate(["Validation", "Test"]):
        cx = x0 + slot * (i + 0.5)
        for j, v in enumerate(vals[key]):
            bx = cx + (j - (len(vals[key]) - 1) / 2) * (bw + gw) - bw / 2
            body.append(bar(bx, yb, bw, yb - sy(v), f"c{j + 1}"))
            body.append(text(bx + bw / 2, sy(v) - 8, f4(v), size=13, anchor="middle", weight="600"))
        body.append(text(cx, yb + 22, L["split_groups"][i], size=14, anchor="middle"))
    desc = "; ".join(f"{L['split_groups'][i]}: " + ", ".join(f"{L['split_series'][j]} {f4(v)}" for j, v in enumerate(vals[k]))
                     for i, k in enumerate(["Validation", "Test"]))
    return svg(W, H, body, L["split_title"], desc), vals


# ---------------------------------------------------------------- main
def main():
    report = {}
    for lang in ("en", "tr"):
        d = OUT / lang
        d.mkdir(parents=True, exist_ok=True)
        s, hero = fig_hero(lang)
        (d / "fig1_protocol_ladder.svg").write_text(s, encoding="utf-8")
        (d / "fig2_three_arms.svg").write_text(fig_arms(lang), encoding="utf-8")
        s, sub = fig_subgroups(lang)
        (d / "fig3_subgroup_inflation.svg").write_text(s, encoding="utf-8")
        s, split = fig_split(lang)
        (d / "fig4_split.svg").write_text(s, encoding="utf-8")
        report = {"hero": {"gap": hero["gap"], "dL": hero["dL"], "k": hero["k"]}, "split": split,
                  "subgroups": {str(k): v for k, v in sub.items()}}
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
