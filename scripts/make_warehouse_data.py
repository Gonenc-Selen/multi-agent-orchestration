"""Favorita 'Store Sales' verisinden 'ortak depo' oyununun haftalık talep penceresini üretir.

3 bölge (ajan) = 3 ürün ailesi, faz farkı kanıtlanmış üçlü:
  Z1 = GROCERY I                  (istikrarlı çapa)
  Z2 = SCHOOL AND OFFICE SUPPLIES (Ağustos zirvesi)
  Z3 = FROZEN FOODS               (Aralık zirvesi)

Her bölgenin haftalık talebi, kendi KÜRESEL maksimumuna göre 0..peak_target'e normalize
edilir (pencere içindeki göreli büyüklükler GERÇEK kalsın: yazın Z3 düşük durur).

Çıktı kolonları anlamlı ve depoya özgü:  date, z1_demand, z2_demand, z3_demand
(Depoda PV/güneş yok → PV kolonu üretilmez. Motor bunu senaryodaki pv_suffix=null ile bilir.)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

FAMILIES = {
    "z1": "GROCERY I",
    "z2": "SCHOOL AND OFFICE SUPPLIES",
    "z3": "FROZEN FOODS",
}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Favorita train.csv yolu")
    ap.add_argument("--output", default="data/processed/warehouse_window.csv")
    ap.add_argument("--start", default="2016-10-31", help="pencere başı (Pazartesi)")
    ap.add_argument("--weeks", type=int, default=10)
    ap.add_argument("--peak-target", type=float, default=50.0,
                    help="bir bölgenin küresel zirvesi bu değere ölçeklenir (ajan başı yumuşak tavan)")
    ap.add_argument("--scale", type=float, default=1.0, help="kalibrasyon için global çarpan")
    ap.add_argument("--cap", type=float, default=100.0, help="rapor için depo kapasitesi")
    args = ap.parse_args()

    df = pd.read_csv(args.input, parse_dates=["date"])
    df = df[df["family"].isin(FAMILIES.values())].copy()

    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    wk = df.groupby(["week", "family"])["sales"].sum().reset_index()
    pivot = wk.pivot(index="week", columns="family", values="sales").fillna(0.0)

    gmax = pivot.max()  # tüm tarih aralığında küresel maksimum
    norm = (pivot / gmax) * args.peak_target * args.scale

    start = pd.Timestamp(args.start)
    window = norm.loc[norm.index >= start].head(args.weeks)

    out = pd.DataFrame({"date": window.index.normalize()})
    for col, fam in FAMILIES.items():
        out[f"{col}_demand"] = window[fam].round(1).values

    # --- kalibrasyon raporu ---
    demand_cols = [f"{c}_demand" for c in FAMILIES]
    tot = out[demand_cols].sum(axis=1)
    rep = out.copy()
    rep["TOPLAM"] = tot.round(1)
    rep["AŞIM(ham talep)"] = (tot - args.cap).clip(lower=0).round(1)
    print("=== HAFTALIK TALEP PENCERESİ ===")
    print(rep.to_string(index=False))
    print(f"\nKapasite={args.cap:.0f} | ham talep aralığı [{tot.min():.0f}, {tot.max():.0f}]")
    print("Not: taşma ham talepten değil, oyun sırasındaki ÇEKİŞ kararlarından doğar.")

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(outp, index=False)
    print(f"\nYazıldı -> {outp}")

if __name__ == "__main__":
    main()
