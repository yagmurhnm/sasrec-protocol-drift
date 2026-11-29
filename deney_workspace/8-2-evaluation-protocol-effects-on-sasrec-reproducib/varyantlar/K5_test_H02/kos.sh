#!/bin/bash
# K5 ikinci test açılışı (H02_P2): 12 koşumu sırayla koşar. Var olan run'ı kosum.py rc=2 ile atlar (üzerine yazmaz).
cd "$(dirname "$0")/../.." || exit 1
PY=/Users/yagmurbetultugcu/Desktop/ostimtech/YZL516-YapayZeka/.venv/bin/python
$PY varyantlar/K5_test_H02/plan.py komutlar > varyantlar/K5_test_H02/komutlar.txt || exit 1
echo "[kos] başlangıç $(date +%FT%T) satır $(wc -l < varyantlar/K5_test_H02/komutlar.txt)"
while IFS= read -r c; do
  echo "[kos] $(date +%T) $(echo "$c" | grep -o -- '--run-id [^ ]*')"
  bash -c "$c" > /dev/null 2>&1; echo "[kos]   rc=$?"
done < varyantlar/K5_test_H02/komutlar.txt
echo "[kos] bitiş $(date +%FT%T)"
