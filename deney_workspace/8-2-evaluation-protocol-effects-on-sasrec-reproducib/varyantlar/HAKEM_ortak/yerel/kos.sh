#!/bin/bash
# Hakem R11/R12/R14 YEREL CPU koşumu (kullanıcı kararı 2026-10-14: Colab yerine yerel CPU, M3 Pro).
# komutlar.txt: 9 kosum.py satırı (R14, R12, R11 × 3 seed) + 3 birlestir. Var olan run'ı kosum.py rc=2 ile atlar.
# Bir kontrolün herhangi bir seed'i rc≠0 ise o kontrolün birlestir'i atlanır (rc=9 = kimlik tutmadı → DUR).
cd "$(dirname "$0")/../../.." || exit 1
PY=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
echo "[yerel] başlangıç $(date +%FT%T)"
$PY - <<'PY2'
import hashlib, json, datetime
f = ["varyantlar/HAKEM_R11/BEKLENTI.md", "varyantlar/HAKEM_R12/BEKLENTI.md", "varyantlar/HAKEM_R14/BEKLENTI.md",
     "varyantlar/HAKEM_ortak/ONKAYIT_MUHUR.txt", "varyantlar/HAKEM_ortak/ortak.py", "varyantlar/HAKEM_ortak/revizyon_kontrol.py",
     "colab/revizyon-paket.zip", "colab/revizyon-kontrol.ipynb"]
d = {"zaman_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
     "kosum_yeri": "yerel CPU (M3 Pro), Colab yerine kullanıcı kararıyla (2026-10-14)",
     "sha256": {p: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in f}}
json.dump(d, open("varyantlar/HAKEM_ortak/yerel/kosum_kaydi_baslangic.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(d, ensure_ascii=False))
PY2
declare -a HATA
while IFS= read -r c; do
  case "$c" in
    *"birlestir --kontrol"*)
      k=$(echo "$c" | grep -o -- '--kontrol R1[124]' | cut -d' ' -f2)
      if echo "${HATA[*]}" | grep -q "$k"; then echo "[yerel] $k: bir seed rc≠0 → birlestir atlandı"; continue; fi
      echo "[yerel] $(date +%T) birlestir $k"; bash -c "$c"; echo "[yerel]   rc=$?";;
    *)
      rid=$(echo "$c" | grep -o -- '--run-id [^ ]*' | cut -d' ' -f2)
      echo "[yerel] $(date +%T) $rid"
      bash -c "$c" > /dev/null 2>&1; r=$?; echo "[yerel]   rc=$r"
      grep -h "^\[r1" "runs/$rid/stdout.log" 2>/dev/null | sed 's/^/[yerel]     /'
      if [ $r -ne 0 ] && [ $r -ne 2 ]; then HATA+=("$(echo $rid | cut -d_ -f2)"); fi;;
  esac
done < varyantlar/HAKEM_ortak/yerel/komutlar.txt
echo "[yerel] bitiş $(date +%FT%T)"
