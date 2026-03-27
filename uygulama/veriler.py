import glob
import os
import re
import pandas as pd
from bs4 import BeautifulSoup

def temizle(txt: str) -> str:
    return " ".join((txt or "").split()).strip()

def km_to_int(km_str: str):
    s = re.sub(r"[^\d]", "", km_str or "")
    return int(s) if s else None

def fiyat_to_int(fiyat_str: str):
    s = (fiyat_str or "").replace("TL", "")
    s = re.sub(r"[^\d]", "", s)
    return int(s) if s else None

tum = []

# pages altındaki tüm html’leri tara (model klasörleri dahil)
for fp in glob.glob(r"pages\**\*.html", recursive=True):
    # model adını klasörden al: pages\fluence\fluence_01.html -> fluence
    parts = fp.split(os.sep)
    model = parts[1] if len(parts) > 2 else "bilinmiyor"
    model = model.strip().lower()

    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "lxml")

    rows = soup.select("tr.searchResultsItem")
    if not rows:
        continue

    for r in rows:
        tag_td = r.select_one("td.searchResultsTagAttributeValue")
        motor_paket = temizle(tag_td.get_text(" ")) if tag_td else ""

        title_a = r.select_one("td.searchResultsTitleValue a.classifiedTitle")
        baslik = temizle(title_a.get_text(" ")) if title_a else ""

        attrs = [temizle(td.get_text(" ")) for td in r.select("td.searchResultsAttributeValue")]
        yil = attrs[0] if len(attrs) > 0 else ""
        km = attrs[1] if len(attrs) > 1 else ""
        renk = attrs[2] if len(attrs) > 2 else ""

        fiyat_td = r.select_one("td.searchResultsPriceValue")
        fiyat = temizle(fiyat_td.get_text(" ")) if fiyat_td else ""

        tarih_td = r.select_one("td.searchResultsDateValue")
        tarih = temizle(tarih_td.get_text(" ")) if tarih_td else ""

        konum_td = r.select_one("td.searchResultsLocationValue")
        konum = temizle(konum_td.get_text(" ")) if konum_td else ""

        tum.append({
            "kaynak_dosya": fp,
            "marka": "Renault",
            "model": model.capitalize(),
            "motor_paket": motor_paket,
            "ilan_basligi": baslik,
            "yil": int(yil) if yil.isdigit() else None,
            "km_str": km,
            "km": km_to_int(km),
            "renk": renk,
            "fiyat_str": fiyat,
            "fiyat": fiyat_to_int(fiyat),
            "tarih": tarih,
            "konum": konum,
        })

df = pd.DataFrame(tum)

# fiyat boşsa at
df = df.dropna(subset=["fiyat"])

# tekrarları azalt
df = df.drop_duplicates(subset=["ilan_basligi", "yil", "km", "fiyat"])

out_xlsx = "renault_sedan_dataset.xlsx"
out_csv = "renault_sedan_dataset.csv"

df.to_excel(out_xlsx, index=False)
df.to_csv(out_csv, index=False, encoding="utf-8-sig")

print(f"OK ✅ Toplam satır: {len(df)}")
print(f"Çıktılar: {out_xlsx} ve {out_csv}")