# EVREN CV Evaluation, Threshold Calibration & ONNX Visual Audit

[![CI](https://github.com/osimsek86/evren-cv-eval-visual-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/osimsek86/evren-cv-eval-visual-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Saf **NumPy + OpenCV** tabanlı nesne tespiti (object detection) model değerlendirme, güven eşiği (`conf`) kalibrasyonu ve **GT vs. ONNX Prediction** görsel hata denetim paketi.

> Bu paket, `1× NVIDIA H200 (141 GB HBM3e, AMP)` üzerinde `4` farklı bilgisayarlı görü alanında yürütülen çoklu-mimari (`YOLO26`, `YOLO11`, `YOLOv9c`, `RT-DETR-L`, `D-FINE-M`, `RF-DETR-Base`) deneylerinden çıkan üretim kalite kapılarını tekrarlanabilir kılmak için geliştirilmiştir.

---

## Temel Yetenekler

1. **`analyze_map_gap(map50, map50_95)`:** `mAP@50` ile `mAP@50-95` arasındaki farktan kutu hassasiyeti teşhisi (`tight_localization` / `moderate_boundary_uncertainty` / `severe_box_drift_or_tiny_targets`).
2. **`calibrate_conf_threshold(...)`:** Üretimde sabit `conf=0.25` yerine doğrulama kümesinde **F1-optimal** veya **`min_recall` garantili** güven eşiğini otomatik seçer.
3. **`build_gt_vs_pred_panel(...)`:** Dışa aktarılan `.onnx` modelinde `RGB/BGR`, `ImageNet` normalizasyon, `C+1` arka plan veya letterbox kayması hatalarını 5 saniyede yakalayan yan yana `GROUND TRUTH` (yeşil) vs. `ONNX PREDICTION` (turuncu) görsel denetim kolajı üretir.

---

## 4 Alanda Doğrulanmış Kutu Hassasiyeti Uçurumu (`1× NVIDIA H200`)

| Alan | Lider Mimari | `mAP@50` | `mAP@50-95` | Fark (`Δ`) | Teşhis |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Trafik Levhaları (`49` sınıf)** | `YOLOv9c (768px)` | %87,66 | **%74,05** | `-13,6` | `tight_localization` |
| **Mikroskopi L929 (`6` sınıf)** | `YOLO26m` | %83,42 | **%63,61** | `-19,8` | `moderate_boundary_uncertainty` |
| **Cilt Lezyonu (`4` sınıf)** | `RF-DETR-Base` | %81,17 | **%56,80** | `-24,4` | `moderate_boundary_uncertainty` |
| **Yüksek Gerilim İzolatör (`7` sınıf)** | `YOLO26l (960px)` | %66,26 | **%28,41** | `-37,9` | `severe_box_drift_or_tiny_targets` |

---

## Kurulum ve Test

```bash
pip install -e ".[dev]"
pytest -v
```

## Hızlı Kullanım

```python
import numpy as np
from cv_eval_audit import calibrate_conf_threshold, analyze_map_gap, build_gt_vs_pred_panel

print(analyze_map_gap(81.17, 56.80))
# {'map50': 81.17, 'map50_95': 56.8, 'gap_points': 24.37, 'diagnosis': 'moderate_boundary_uncertainty'}
```

## İlgili Açık Kaynak Varlıklar
- **Çoklu-Mimari CV & ONNX Benchmark (GitHub):** [osimsek86/evren-multiarch-cv-onnx-benchmark](https://github.com/osimsek86/evren-multiarch-cv-onnx-benchmark)

> **Not:** Paylaşılan metrikler kendi kontrollü deneylerimizin gözlemidir; kesin kural veya garanti taşımaz. Üretim sistemlerinde kendi veri setiniz ve hedef donanımınız üzerinde doğrulama yapmanız önerilir.
