#!/usr/bin/env python3
"""K3 içe aktarım — kaynak sonuçları mühürle (yalnız stdlib + isteğe bağlı PyMuPDF).

Önceki çalışmanın (workspace dışı, salt okunur) sonuç dosyalarını `sonuclar/muhurlu/kaynak/` altına
BAYT-BAYT kopyalar, Drive zip'inde results.json'ı olmayan seed'ler (1234, 2020) için aynı şemada
TÜRETİLMİŞ seed dosyası yazar ve tüm dosyaların + checkpoint'lerin sha256'larını
`sonuclar/muhurlu/MUHUR.json`'a kaydeder. Var olan bir mühürlü dosya FARKLI içerikle yeniden
yazılmaya çalışılırsa durur (rc=3) — mühür üzerine yazılmaz.

    python -I scripts/muhurle_kaynak.py --ws . --onceki ../../../

Türetilmiş dosyalarda yalnız kaynakta açıkça bulunan sayılar yer alır (hit@10 valid için kaynakta
yok → yazılmaz; LOO'da recall@10 ile eşit olduğu bilinse de türetilmez).
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SEEDS = ["42", "1234", "2020"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guvenli_yaz(hedef: Path, veri: bytes):
    if hedef.exists():
        if hedef.read_bytes() != veri:
            sys.exit(f"DUR: {hedef} zaten var ve içerik FARKLI (mühür üzerine yazılmaz).")
        return "zaten-ayni"
    hedef.write_bytes(veri)
    return "yazildi"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--onceki", required=True, help="önceki çalışmanın proje kökü (YZL516-YapayZeka/)")
    a = ap.parse_args()
    ws, onc = Path(a.ws).resolve(), Path(a.onceki).resolve()
    kd = ws / "sonuclar" / "muhurlu" / "kaynak"
    kd.mkdir(parents=True, exist_ok=True)
    olay = {}

    # 1) Bayt-bayt kopyalar (önceki çalışmanın sonuç dosyaları)
    kopyalar = {
        "onceki_sonuclar.json": onc / "sonuclar" / "sonuclar.json",
        "onceki_sampled100_3seed.json": onc / "sonuclar" / "sampled100_3seed.json",
        "onceki_sampled100_degerlendirme.py": onc / "sonuclar" / "sampled100_degerlendirme.py",
        "onceki_RAPOR.md": onc / "sonuclar" / "RAPOR.md",
    }
    for ad, src in kopyalar.items():
        olay[ad] = guvenli_yaz(kd / ad, src.read_bytes())

    # 2) Drive zip'indeki seed_42/results.json (zaten kopyalanmıştı) → zip içeriğiyle bayt eşitliği
    zp = onc / "drive-download-20261006T192724Z-1-001.zip"
    with zipfile.ZipFile(zp) as z:
        zip_r42 = z.read("seed_42/results.json")
        zip_uyeler = {i.filename: {"bayt": i.file_size, "tarih": "%04d-%02d-%02d %02d:%02d" % i.date_time[:5]}
                      for i in z.infolist()}
    olay["zip_seed_42_results.json"] = guvenli_yaz(kd / "zip_seed_42_results.json", zip_r42)

    # 3) Colab PDF'indeki seed tablosu (doğrulama + test, 3 seed) — metin olarak, sayfa no ile
    pdf = onc / "SASRec_ml1m_colab.ipynb - Colab.pdf"
    pdf_metin_ad = "colab_pdf_seed_tablosu.txt"
    try:
        import fitz  # PyMuPDF
        sayfalar = [p.get_text() for p in fitz.open(pdf)]
        idx = next(i for i, t in enumerate(sayfalar) if "Doğrulama (en iyi epoch):" in t)
        t = sayfalar[idx]
        bas, son = t.index("Doğrulama (en iyi epoch):"), t.index("SASRec @ ml-1m  ->")
        metin = (f"# Kaynak: {pdf.name} (sha256 {sha256(pdf)}), PDF sayfası {idx + 1}/{len(sayfalar)}\n"
                 f"# PyMuPDF {fitz.VersionBind} get_text() çıktısı, değiştirilmeden kesit alındı.\n\n"
                 + t[bas:son])
        olay[pdf_metin_ad] = guvenli_yaz(kd / pdf_metin_ad, metin.encode("utf-8"))
    except Exception as e:  # PyMuPDF yoksa yalnız PDF hash'i mühürlenir
        olay[pdf_metin_ad] = f"atlandi: {e}"

    # 4) Zip'te results.json'ı olmayan seed'ler için türetilmiş seed dosyası (zip_seed_42 şemasıyla)
    snc = json.loads((onc / "sonuclar" / "sonuclar.json").read_text(encoding="utf-8"))
    s100 = json.loads((onc / "sonuclar" / "sampled100_3seed.json").read_text(encoding="utf-8"))
    r42 = json.loads(zip_r42)
    tutarlilik = {}
    for s in SEEDS:
        v, t = snc["seedler"][s]["valid"], snc["seedler"][s]["test"]
        sv, st = s100["seedler"][s]["sampled_valid"], s100["seedler"][s]["sampled_test"]
        if s == "42":  # zip'teki birincil dosya ile önceki rapor tutarlı mı?
            bvr = r42["result"]["best_valid_result"]
            tutarlilik["42_zip_vs_onceki_sonuclar"] = all(
                abs(bvr[k] - v[k]) < 1e-12 for k in v) and all(
                abs(r42["result"]["test_result"][k] - t[k]) < 1e-12 for k in t) and (
                r42["sampled_valid"] == sv and r42["sampled_test"] == st)
            continue
        tur = {
            "_kaynak": {
                "tur": "TURETILMIS (bayt-bayt kopya değil)",
                "neden": f"Drive zip'inde seed_{s}/results.json yok (yalnız seed_42 için var).",
                "alanlar": {
                    "result.best_valid_result, result.test_result": "onceki_sonuclar.json → seedler." + s +
                    ".valid/.test (önceki çalışmanın Colab T4 çıktısı; birincil kanıt colab_pdf_seed_tablosu.txt)",
                    "sampled_valid, sampled_test": "onceki_sampled100_3seed.json → seedler." + s +
                    " (Mac CPU yeniden değerlendirmesi, 2026-10-06)",
                    "result.best_valid_score": "= best_valid_result.ndcg@10 (valid_metric NDCG@10)",
                },
                "eksik": "valid hit@10 kaynakta yok → yazılmadı (türetilmedi).",
                "kaynak_sha256": {
                    "onceki_sonuclar.json": sha256(kd / "onceki_sonuclar.json"),
                    "onceki_sampled100_3seed.json": sha256(kd / "onceki_sampled100_3seed.json"),
                },
            },
            "result": {
                "best_valid_score": v["ndcg@10"],
                "valid_score_bigger": True,
                "best_valid_result": dict(v),
                "test_result": dict(t),
            },
            "sampled_valid": sv,
            "sampled_test": st,
        }
        ad = f"turetilmis_seed_{s}_results.json"
        olay[ad] = guvenli_yaz(kd / ad, (json.dumps(tur, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))

    # 5) MÜHÜR: kaynak/ altındaki her dosya + checkpoint'ler + workspace dışı ham kanıtlar
    muhur = {
        "olusturma_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "betik": "scripts/muhurle_kaynak.py",
        "aciklama": "K3 içe aktarım mührü. Yeniden eğitim yok (kullanıcı kararı 2026-10-07). "
                    "Değerler önceki çalışmadan; checkpoint'ler Drive zip'inden bayt-bayt.",
        "kaynak_dosyalar": {p.name: {"sha256": sha256(p), "bayt": p.stat().st_size}
                            for p in sorted(kd.iterdir()) if p.is_file() and not p.name.startswith(".")},
        "checkpointler": {},
        "workspace_disi_ham_kanit": {},
        "tutarlilik": tutarlilik,
        "olaylar": olay,
    }
    with zipfile.ZipFile(zp) as z:
        zip_hash = {i.filename: hashlib.sha256(z.read(i.filename)).hexdigest() for i in z.infolist()}
    for s in SEEDS:
        for f in ("best", "last"):
            p = ws / "rakip" / "checkpoints" / f"seed_{s}" / f"SASRec-{f}.pth"
            zad = f"seed_{s}/SASRec-{f}.pth"
            h = sha256(p)
            muhur["checkpointler"][f"seed_{s}/SASRec-{f}.pth"] = {
                "sha256": h, "bayt": p.stat().st_size,
                "zip_uyesi": zad, "zip_sha256": zip_hash.get(zad), "zip_ile_ayni": h == zip_hash.get(zad),
                "zip_tarih": zip_uyeler.get(zad, {}).get("tarih"),
            }
    for ad in ["drive-download-20261006T192724Z-1-001.zip", "SASRec_ml1m_colab.ipynb",
               "SASRec_ml1m_colab.ipynb - Colab.pdf", "ilkegitim.pdf"]:
        p = onc / ad
        muhur["workspace_disi_ham_kanit"][ad] = {"sha256": sha256(p), "bayt": p.stat().st_size,
                                                 "yol": str(p)}
    if not all(c["zip_ile_ayni"] for c in muhur["checkpointler"].values()):
        print("UYARI: checkpoint ile zip üyesi farklı!", file=sys.stderr)
    mp = ws / "sonuclar" / "muhurlu" / "MUHUR.json"
    if mp.exists():
        eski = json.loads(mp.read_text(encoding="utf-8"))
        for blok in ("kaynak_dosyalar", "checkpointler"):
            for k, v in eski.get(blok, {}).items():
                if k in muhur[blok] and muhur[blok][k]["sha256"] != v["sha256"]:
                    sys.exit(f"DUR: mühürlü {blok}/{k} sha256 değişmiş ({v['sha256']} → {muhur[blok][k]['sha256']}).")
        muhur["olusturma_utc"] = eski.get("olusturma_utc", muhur["olusturma_utc"])
    mp.write_text(json.dumps(muhur, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"olaylar": olay, "tutarlilik": tutarlilik,
                      "checkpoint_zip_ayni": {k: v["zip_ile_ayni"] for k, v in muhur["checkpointler"].items()}},
                     ensure_ascii=False, indent=1))
    print("yazıldı:", mp)


if __name__ == "__main__":
    main()
