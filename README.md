# YOLOv8 Tabanli ADAS Projesi

Bu proje, YOLOv8 ile **bicycle** ve **scooter** nesnelerini algilar, tahmini mesafe hesaplar ve kritik mesafede sesli uyari verir. Arayuz, Streamlit tabanli bir panel olarak tasarlanmistir.

## Proje Yapisi

- `app.py`: Streamlit giris noktasi, canli kamera goruntusu ve anlik durum paneli.
- `vision_engine.py`: `ADASDetector` sinifi (model yukleme, inference, mesafe hesabi).
- `alert_manager.py`: Pygame tabanli sesli uyari yonetimi.
- `config.py`: Tum merkezi sabitler ve dosya yollari.
- `requirements.txt`: Bagimlilik listesi.

## Gereksinimler

- Python 3.10+ (onerilir)
- `best.pt` modeli (proje klasorunde)
- `bip.mp3` uyari sesi (proje klasorunde)
- Kamera erisimi

## Kurulum

1. Sanal ortam olusturun ve aktif edin:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Bagimliliklari kurun:

```powershell
pip install -r requirements.txt
```

3. `best.pt` ve `bip.mp3` dosyalarini proje kok dizinine kopyalayin.

## Calistirma

```powershell
streamlit run app.py
```

Tarayicida acilan panelde:
- Sol bolumde canli kamera akisinda tespit kutularini gorursunuz.
- Sol yan panelde nesne durumu, en yakin mesafe ve uyari durumu gosterilir.

## Notlar

- Kamera acilamazsa `config.py` icindeki `CAMERA_INDEX` degerini degistirin (ornegin `0` veya `1`).
- Ses dosyasi bulunamazsa uygulama calismaya devam eder, sadece beep sesi oynatilmaz.
- Kritik mesafe esigini `config.py` icindeki `WARNING_DISTANCE` ile ayarlayabilirsiniz.
