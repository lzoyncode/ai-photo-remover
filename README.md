# Toplu AI Remove — nArt

AI-powered batch object removal tool for photos, built around the **LaMa** inpainting model. Think of it as a "Picsart Remove" clone — but instead of processing one photo at a time, you mark the regions to remove on many photos first, then process **all of them with a single click**.

100% local: no API keys, no cloud services, no account required. The AI model runs on your own machine (CPU or GPU).

🇹🇷 *Türkçe açıklama aşağıdadır.*

## Features

- **Batch workflow**: add multiple photos, brush-mask each one, process them all at once
- **Two engines**:
  - `AI (LaMa)` — high-quality neural inpainting (default)
  - `Fast (OpenCV)` — instant TELEA inpainting fallback if the AI model isn't available
- Zoom, pan, adjustable brush size, undo (Ctrl+Z), eraser
- Per-photo mask persistence — switch between photos in the list without losing your brush strokes
- Only the masked region + surroundings gets reprocessed, so large photos stay fast and full resolution is preserved
- Optional GPU acceleration (CUDA) for 5–10x speed on NVIDIA cards

## Installation

1. Install Python 3.10+ from [python.org](https://python.org) (check "Add to PATH" during setup).
2. Double-click `start.bat` (Windows). Dependencies install automatically on first run (torch is large, a few minutes).
3. On the first "Process All" click, the AI model (~200 MB) downloads once and is cached locally.

### Manual setup (macOS/Linux or if you prefer a venv yourself)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python toplu_remove.py
```

## Usage

1. Click **"📂 Add Photos"** (or drag-and-drop files/folders onto the window).
2. Select a photo from the left-hand list, brush over the area(s) to remove.
   - Scroll wheel: zoom · Right-click + drag: pan
   - `[` / `]`: brush size · `E`: brush/eraser toggle · `Ctrl+Z`: undo
3. Move to the next photo and mask it too — your strokes are saved per photo (shown as 🖌️ in the list).
4. Click **"🚀 Process All & Save"** — every masked photo is cleaned by the AI in sequence and saved to the `removed_output` folder as `name_clean.jpg`.
   (Change the destination first with "📁 Output Folder" if you like.)
5. Check "Show result if processed" to preview the cleaned output for a given photo.

## Tips

- Mask the full object **plus its shadow** for a cleaner result.
- GPU acceleration: see the note in `requirements.txt` for installing the CUDA build of torch.

## Requirements

See `requirements.txt`. Core dependencies: `pillow`, `numpy`, `opencv-python`, `torch`, `simple-lama-inpainting`, `tkinterdnd2`.

## License

MIT — see `LICENSE`.

---

## Türkçe

Picsart'ın "Remove" özelliği tarzında, yapay zeka (**LaMa** modeli) destekli nesne silme aracı. Farkı: birden çok fotoğrafı ekleyip her birinde silinecek bölgeleri fırçayla işaretledikten sonra **tek tıkla** hepsini işleyip otomatik kaydediyor.

Tamamen yerel çalışır: API anahtarı, bulut servisi veya hesap gerekmez. Yapay zeka modeli kendi bilgisayarınızda (CPU veya GPU) çalışır.

### Kurulum

1. Python 3.10+ kurulu olsun ([python.org](https://python.org) — "Add to PATH" işaretli).
2. `start.bat`'a çift tıkla. Paketler otomatik kurulur (torch büyük, birkaç dk).
3. İlk "TÜMÜNÜ İŞLE" tıklamasında AI modeli (~200 MB) bir kez indirilir.

### Kullanım

1. **"📂 Fotoğraf Ekle"** ile fotoğrafları seç (veya pencereye sürükle-bırak).
2. Soldaki listeden fotoğrafa tıkla, silinecek yerleri fırçayla boya.
   - Fare tekerleği: zoom · Sağ tık + sürükle: kaydır
   - `[` / `]`: fırça boyutu · `E`: fırça/silgi · `Ctrl+Z`: geri al
3. Listeden diğer fotoğrafa geç, onu da boya (işaretler kaybolmaz, 🖌️ olarak görünür).
4. **"🚀 TÜMÜNÜ İŞLE ve KAYDET"** → hepsi sırayla AI ile temizlenir, `removed_output` klasörüne `isim_temiz.jpg` olarak kaydedilir.
5. "İşlenmişse sonucu göster" kutusunu işaretleyerek sonucu önizleyebilirsin.

### İpuçları

- Nesnenin tamamını + gölgesini boyarsan sonuç çok daha temiz olur.
- GPU hızlandırma için `requirements.txt` içindeki nota bak.
