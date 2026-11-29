#!/bin/bash
# D-2 teşhisi: 3 seed'i scripts/kosum.py ile sırayla koşar (run D2_teshis_s<seed>), sonra birlestir.
# Var olan run'ı kosum.py rc=2 ile atlar (üzerine yazmaz). Ön-kayıt: BEKLENTI.md.
cd "$(dirname "$0")/../.." || exit 1
if pgrep -f "K5_test_H02/kos.sh" > /dev/null && [ "${D2_ZORLA:-0}" != "1" ]; then
  echo "[d2] K5_test_H02/kos.sh hâlâ koşuyor; CPU paylaşılmasın diye başlamıyorum (D2_ZORLA=1 ile geçersiz kılınır)"; exit 3
fi
echo "[d2] başlangıç $(date +%FT%T) satır $(wc -l < varyantlar/D2_teshis/komutlar.txt)"
hata=0
while IFS= read -r c; do
  case "$c" in
    *"teshis.py birlestir"*)
      if [ $hata -ne 0 ]; then echo "[d2] seed koşumlarından biri rc≠0 → birlestir atlandı"; continue; fi
      echo "[d2] $(date +%T) birlestir"; bash -c "$c"; echo "[d2]   rc=$?";;
    *)
      echo "[d2] $(date +%T) $(echo "$c" | grep -o -- '--run-id [^ ]*')"
      bash -c "$c" > /dev/null 2>&1; r=$?; echo "[d2]   rc=$r"; [ $r -ne 0 ] && hata=1;;
  esac
done < varyantlar/D2_teshis/komutlar.txt
echo "[d2] bitiş $(date +%FT%T)"
