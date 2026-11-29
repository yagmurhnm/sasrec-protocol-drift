# Ortam Kurulumu — 8.2

## Hedef
- **Tam koşumlar:** Colab/Kaggle T4 (hedef D, yarı-manuel). Defter: `colab/8-2-sasrec.ipynb` (K3'te rakip-kurucu üretir).
- **Duman testleri:** yerel Apple M3 Pro CPU (ortam-yerel.md, rc=10). Duman sayıları makaleye girmez.

## Yerel (duman) ortamı
- Mevcut proje venv'i: Python 3.9.6, torch 2.8.0 (CPU), recbole 1.2.1 (ortam-yerel.md).
- Not: hesaplama-hedefi.md §4 Python 3.10–3.12 önerir; duman için mevcut venv yeterliyse kullanılır, değilse `uv venv env/.venv -p 3.11` (rakip-kurucu karar verir ve buraya yazar).

## Colab ortamı
- (K3'te doldurulacak: python/torch/CUDA sürümleri, `pip freeze` → env/requirements-colab.lock, `torch.cuda.is_available()` çıktısı.)
