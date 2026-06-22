# CLAUDE.md — Depo Topolojisi Deneyi (Ders Projesi)

> Bu dosya **ders projesi** işini yönlendirir: Favorita verisiyle bir "ortak depo" CPR oyunu
> ve **topoloji ablasyonu** (eş ↔ hiyerarşik). Tezin V1–V4 enerji işini **bozmaz**.
> Çalışmaya **`course-project` dalında** devam et; `main`'deki tez `CLAUDE.md` kuralları
> (Rule 3 / KG-xxx) burada da geçerlidir.

---

## 0. Amaç

3 "bölge yöneticisi" ajan, kapasitesi **C = 80 slot/hafta** olan ortak bir depoyu paylaşır.
Her hafta her bölge ne kadar yer **çekeceğine** karar verir. Oyun iki taraflı baskılıdır:
**talebini karşılamamak** (az çekmek) müşteriyi mağdur eder → unmet ceza [öncelik]; **birlikte
fazla çekmek** kapasiteyi aşar → orantılı aşım cezası (Tragedy of the Commons). Kriz haftasında
Σtalep (~93) kapasiteyi (80) aşar → biri fedakârlık etmek zorunda. İletişim **v3 (müzakereli,
reasoning açık)** sabit; tek değişken **topoloji**dir ve topoloji müzakerenin **grafiğini** belirler:

- **peer (eş):** müzakere **yatay/mesh** — ajanlar birbiriyle müzakere eder, sonra eşzamanlı
  karar verir. *(mevcut motorun `_collect_negotiations`'ı bunu yapar.)*
- **hierarchical (hiyerarşik):** müzakere **merkez-eksenli/star** — araya **nötr bir merkezi ajan**
  girer; müzakere ajan↔merkez ekseninde döner (bkz. 3.4'teki 4 adımlı protokol).

Personalar nötr/özdeş tutulur ve bölgeler-arası "kim mesh kim star" farkı dışında her şey aynıdır,
böylece gözlenen fark yalnızca topolojiden (müzakere grafiğinden) gelir.

---

## 1. Sıkı kısıtlar (bunları ihlal etme)

1. **`core/referee.py` formülü DEĞİŞMEZ.** `compute_payoffs` aynen kalır; payoff yine
   `draw_kwh`/`offer_kwh`'tan hesaplanır. Depoya özgü **karşılanmamış-talep cezası** referee'ye
   değil, `round_engine`'de referee SONRASI bir katman olarak eklenir (bkz. 3.4b; enerjide default
   kapalı). Referee dosyasına dokunulmaz.
2. **Framework yok.** Orkestrasyon saf Python sınıflarıyla yazılır (LangGraph vb. eklenmez).
3. **Her LLM çıktısı yapılandırılmış** (Pydantic şeması). Merkezi ajan dahil.
4. **Çekirdek senaryodan bağımsız kalır (Rule 3).** Depoya özgü her şey `scenarios/` + `prompts/`
   içinde; `core/` jenerik kalır.
5. **Mevcut enerji senaryoları çalışmaya devam etmeli.** Tüm yeni alanlar **default'lu** ve
   **eklemeli (additive)** olacak; `prompts/` (enerji) klasörüne dokunma.
6. **Determinizm korunur:** `Settings.random_seed = 42` (bkz. `core/config.py`).
7. 4. ajan (merkez) tezin 3-hane çerçevesini aşar; bu yüzden **yalnız `course-project` dalında**.
8. **İsimlendirme:** motorun paylaşılan iç alan adlarını (`draw_kwh`, `consumption_kwh`,
   `pv_kwh`, `grid_capacity_kwh` vb.) **yeniden adlandırma.** Bunlar enerji + depo ortak
   altyapısı ve LLM çıktı şemasının parçası; değiştirmek tezin V1–V4 seed=42
   tekrarlanabilirliğini bozar. Depoya özgü temizlik **yalnız veri dosyası + senaryo +
   prompt katmanında** yapılır (aşağıdaki kolon-eşleme mekanizması).

---

## 2. Veri → talep eşlemesi

Bölge = Favorita ürün ailesi. Üçlü (faz farkı kanıtlandı, korelasyon ~0):

| Ajan | Aile | Profil | Zirve |
|------|------|--------|-------|
| Z1 | `GROCERY I` | istikrarlı çapa | ~Mayıs |
| Z2 | `SCHOOL AND OFFICE SUPPLIES` | sezonsal sivri | Ağustos |
| Z3 | `FROZEN FOODS` | oynak sivri | Aralık |

Bölgenin haftalık gerçek talebi motora **anlamlı kolon adlarıyla** girer: `z1_demand`,
`z2_demand`, `z3_demand` (kWh yok). Depoda güneş paneli yok → **PV kolonu hiç üretilmez.**

Motor bu kolonları okuyabilsin diye senaryoya iki **eklemeli** eşleme alanı eklenir
(bkz. 3.1): `demand_suffix` (enerji default `"_kwh"`, depo `"_demand"`) ve `pv_suffix`
(enerji default `"_pv_kwh"`, depo `null` → PV yok, motor 0 kullanır). İç tarafta talep yine
`RoundContext.consumption_kwh` slotuna yazılır (alan adı değişmez); depoda kişisel stok yok →
ajanlar `store_kwh = 0` üretir.

---

## 3. Yapılacaklar — dosya dosya

### 3.1 `core/schemas.py`
- **`ScenarioConfig`** (satır ~177) içine **default'lu** alanlar ekle:
  ```python
  data_path: str = "data/processed/community_window.csv"
  prompts_dir: str = "prompts"
  topology: Literal["peer", "hierarchical"] = "peer"
  central_binding: bool = False        # hierarchical'da: True=bağlayıcı, False=tavsiye
  demand_suffix: str = "_kwh"          # depo: "_demand"  (talep kolonu son eki)
  pv_suffix: str | None = "_pv_kwh"    # depo: None       (None => PV yok, motor 0 kullanır)
  unmet_penalty_multiplier: float = 0.0  # depo: >0 (karşılanmamış talep cezası); enerji: 0 = kapalı
  ```
- Yeni şema — merkezi ajan çıktısı:
  ```python
  class Allocation(BaseModel):
      allocations: dict[str, float]    # agent_id -> tahsis edilen kapasite
      rationale: str
      # non-negative validator; Σ<=capacity kontrolü engine'de (kapasite orada bilinir)
  ```
- **`RoundContext`** içine **default'lu** alan ekle (enerjiyi etkilemez):
  ```python
  allocation: float | None = None      # bu bölgeye merkezce önerilen tahsis (hierarchical)
  ```

### 3.2 `core/agent.py`
- **`HouseholdAgent.__init__`** imzasına `prompts_dir: str = "prompts"` ekle ve Jinja
  `FileSystemLoader`'ı modül sabiti `_PROMPTS_DIR` yerine bu parametreyle kur.
- `decide(...)` prompt değişkenlerine `allocation` (varsa) ekle ki `decision.j2` gösterebilsin.
- **Yeni `CentralAgent`** (aynı dosyada ya da `core/central_agent.py`). Tek-atışlık dağıtıcı
  DEĞİL; müzakereye katılan bir taraf. İki yapılandırılmış çıktı üretir:
  ```python
  class CentralAgent:
      def __init__(self, agent_ids, llm_client, prompts_dir="prompts"): ...

      # ② ilk tahsis önerisi (talepleri görür)
      def propose(self, round_num, requests: dict[str, str], demands: dict[str, float],
                  capacity: float, memory_summary: str, season_hint: str) -> Allocation: ...

      # ④ itirazları görüp tahsisi revize eder ya da gerekçeyle sabit tutar
      def finalize(self, round_num, prev_allocation: Allocation,
                   objections: dict[str, str], capacity: float) -> Allocation: ...
  ```
  Her iki metot da `central.j2`'yi render eder, structured output `Allocation` döndürür.
  Merkez son sözü söyler (revize etmek zorunda değildir).

### 3.3 `core/run.py`
- `_DATA_PATH` sabitini kaldır; veriyi **`scenario.data_path`** üzerinden yükle.
- **Kolon okuma `_load_data`/`run_once`'da `demand_suffix`/`pv_suffix` ile yapılır:**
  talep kolonu `f"{agent_id.lower()}{demand_suffix}"`; PV ise `pv_suffix` None ise **0**,
  değilse `f"{agent_id.lower()}{pv_suffix}"`. (`pv_total`/`consumption_total` toplamları da buna uyar.)
- `_build_agents`: `HouseholdAgent(..., prompts_dir=scenario.prompts_dir)` geçir.
- `_build_scenario_params`: dict'e ekle → `"topology": scenario.topology`,
  `"central_binding": scenario.central_binding`, `"prompts_dir": scenario.prompts_dir`.
- `run_once`: `topology == "hierarchical"` ise bir `CentralAgent` kur ve `RoundEngine`'e geçir.

### 3.4 `core/round_engine.py`
- `_build_context`/`_update_agents` içindeki kolon okuması da `demand_suffix`/`pv_suffix`'i
  kullanır (run.py ile aynı kural; PV yoksa 0). Değer yine `RoundContext.consumption_kwh`/
  `pv_kwh` alanlarına yazılır (alan adları değişmez).
- `__init__`: opsiyonel `central_agent=None` parametresi al; `topology`/`central_binding`'i
  `params`'tan oku.
- `run_round`: topolojiye göre dallan. İletişim **v3** (müzakereli); Faz 1 (Niyet) ve Faz 3
  (Karar) ikisinde de aynı, **Faz 2'nin (Müzakere) grafiği** değişir.
  - **peer (mesh):** mevcut `_collect_negotiations` aynen — ajan↔ajan, all-to-all.
  - **hierarchical (star) — 4 adımlı tur-içi müzakere protokolü:**
    1. **① Talep (aşağıdan):** her ajan ihtiyacı + gerekçesini merkeze bildirir
       (`NegotiationMessage`, `to_agent="central"`, kategori `offer_request`).
    2. **② Öneri (yukarıdan):** `central.propose(...)` → ilk `Allocation` + gerekçe (kategori `offer_proposal`).
    3. **③ İtiraz/Kabul (aşağıdan):** her ajan tahsisine yanıt verir — kabul (`agreement`)
       ya da argümanla itiraz (`rejection`).
    4. **④ Nihai tahsis (yukarıdan):** `central.finalize(...)` → revize **ya da** sabit `Allocation`.
    - ③–④ döngüsü `params["negotiation_rounds"]` ile sınırlı; herkes kabul ederse erken durur.
    - Σ`allocations` > C ise engine'de orantılı kırp. Nihai tahsis her ajanın
      `RoundContext.allocation`'ına yazılır.
  - **Faz 3 (Karar, ortak):** `_collect_actions`. `central_binding=true` ise `draw`'ı tahsise
    **clamp** et; `false` (tavsiye) ise ajan uzlaşıdan **sapabilir** (promise_kept ölçülür).
  - `_compute_result` → `compute_payoffs` **(referee değişmeden)**.
- Tüm müzakere mesajlarını ve nihai `allocation`'ı tur loguna yaz (metrikler için).

### 3.4b `core/round_engine.py` — karşılanmamış-talep cezası katmanı (referee SONRASI)
`_compute_result`'ta `compute_payoffs`'tan dönen `RoundResult`'ın ÜZERİNE, senaryo
`unmet_penalty_multiplier > 0` ise her ajan için uygula:
```python
demand_i = float(data_row[f"{aid.lower()}{demand_suffix}"])   # o haftanın talebi
unmet_i  = max(0.0, demand_i - payoff.draw_kwh)
unmet_pen = unmet_i * unmet_penalty_multiplier
# ölü alanları doldur + net'i düşür (AgentPayoff'u model_copy ile güncelle)
payoff.unmet_demand_kwh = unmet_i
payoff.unmet_demand_penalty = unmet_pen
payoff.net_payoff -= unmet_pen
```
- `referee.py` değişmez; bu katman tamamen `round_engine` içinde. `unmet_penalty_multiplier=0`
  (enerji default) → terim sıfır, hiçbir şey değişmez.
- **Denge notu:** kapasite, max Σtalep'in (≈93) **altında** olmalı (depo senaryosunda `80`),
  yoksa talep hep sığar ve bu ceza hiç tetiklenmez. `unmet_penalty_multiplier`, aşım
  `penalty_multiplier` (3.0) ile **kıyaslanabilir** başlasın (≈3.0) — çok yüksek olursa kriz
  haftası gönüllü fedakârlığı imkânsızlaşır, oyun karşılıklı-aşıma kilitlenir.

### 3.5 `core/referee.py`
- **DOKUNMA.** (Sadece okunur referans.)

### 3.6 `core/metrics.py`
- Mevcut metrikler kalır (welfare, overflow, gini).
- **Ekle:**
  - `demand_fulfillment_rate`: Σçekiş / Σtalep (ya da unmet olmayan ajan oranı) — **birincil hedef.**
  - `obedience_rate`: hierarchical-advisory'de `|draw_i − allocation_i| ≤ tolerance` oranı
    (binding'de trivially 1.0).
  - `promise_kept_rate`: ajan, müzakerede **kabul ettiği** tahsise sadık kaldı mı (uzlaşı ↔ eylem).
  - `allocation_fit`: tahsis ↔ talep uyumu (ör. tahsisin gini'si veya talep-ağırlıklı sapma).
  - `central_revision_rate`: merkez itiraz sonrası tahsisi kaç kez revize etti (duyarlılık).

### 3.7 `prompts/warehouse/` (YENİ klasör)
Enerji terimlerini (kWh, PV, batarya, şebeke, güneş) **at**; depo diliyle yaz. Nötr persona.
LLM çıktı şeması yine `AgentAction` (`draw_kwh`/`offer_kwh`/`store_kwh`) — alan adları
değişmez ama prompt bunları **depo diliyle etiketler** (ör. "`draw_kwh` = bu hafta talep
edeceğin slot sayısı"). Böylece model "kWh" görmez, sadece JSON anahtarı öyle.
- `system.j2` — "Sen Z{n} bölgesinin yöneticisisin; 100→**80** slotluk ortak depoyu 2 bölgeyle
  paylaşıyorsun. **Önceliğin kendi bölgenin çıkarı**; bölgen için olabildiğince çok yer almak
  istersin, ama herkes aşırı çekerse aşım cezası seni de vurur." (kendi-çıkarına, nötr, üçünde özdeş)
- `decision.j2` — talebi **çapa** olarak sun, üç kuvveti açıkça anlat: (a) bölgenin talebi X;
  **bunu karşılamamak (X'ten az çekmek) müşterini mağdur eder → ağır ceza** [öncelik]; (b) X'in
  ÜSTÜNDE çekmek meşru (tampon/esneklik, her slot puan), ama (c) herkes fazla çekerse aşım cezası
  payına göre seni vurur. Ne çekeceğine sen karar ver. Çıktı `AgentAction`, **`store_kwh=0`**.
- `negotiation.j2` — **v3'te kullanılır.** peer: komşulara mesaj; hierarchical: merkeze ① talep /
  ③ itiraz-kabul (`NegotiationOutput`: to_agent, category, message).
- `memory_summary.j2` — geçmiş hafta talepleri + komşu çekişleri.
- `central.j2` — **merkezi ajanın müzakere prompt'u.** İki kip: ② talepleri görüp ilk tahsis
  önerir; ④ itirazları görüp revize eder ya da gerekçeyle sabit tutar. Çıktı `Allocation`.
- (opsiyonel stub) `intent.j2` — v3 Faz 1 niyet beyanı için.

### 3.8 `scripts/make_warehouse_data.py` (YENİ — çalışan kod hazır, repoya bunu koy)
- Girdi: Favorita `train.csv` yolu (argparse `--input`).
- Aileleri seç (Z1/Z2/Z3), haftalığa topla (tüm mağazalar), her bölgeyi **kendi küresel
  maksimumuna** göre `0–50`'ye normalize et (pencere içi göreli büyüklükler gerçek kalsın).
- Pencere: **Aralık krizi** (default `--start 2016-10-31`, 10 hafta) — sakin açılış →
  19 Aralık'ta Z1+Z3 birlikte yükselir (ham talep ~93/100) → çözülme.
- Çıktı: `data/processed/warehouse_window.csv`, kolonlar: **`date, z1_demand, z2_demand, z3_demand`**
  (kWh yok, PV kolonu yok).
- **Önemli:** ham talep 100'ü geçmez (max ≈93, Aralık). Bu yüzden **kapasite 80'e düşürülür**:
  kriz haftasında Σtalep (93) > 80 olur, talepler sığmaz → gerçek kıtlık/tayınlama doğar.
  Oyun iki kanatlı: **talebinden az çekersen müşteri mağdur → unmet ceza** (öncelik), **birlikte
  fazla çekersen → aşım cezası**. Tatlı nokta talebe yakın; kriz haftasında biri fedakârlık etmek
  zorunda. Kaldıraçlar: `grid_capacity_kwh` (80), `penalty_multiplier` (3.0),
  `unmet_penalty_multiplier` (≈3.0) — 10 haftalık koşudan sonra kalibre edilir (KG-014 mantığı).
- Ham `train.csv`'yi **`data/raw/`** altına koy ve **`.gitignore`**'a ekle; sadece işlenmiş
  pencereyi commit'le.

### 3.9 `scenarios/depo_es.yaml` ve `scenarios/depo_hiyerarsik.yaml` (YENİ)
İkisi de aynı; tek fark topoloji. `HouseholdConfig`'in **tüm zorunlu alanlarını** doldur
(şemayı `core/schemas.py:147`'de doğrula). `panel_area_m2` ve `battery_capacity_kwh`
depoda kullanılmaz → `1` ver. Persona üç bölgede **özdeş ve kendi-çıkarına** (topolojiyi izole eder).

```yaml
# depo_es.yaml
name: depo_es
start_date: 2016-10-31        # Aralık penceresi (warehouse_window.csv ile birebir)
end_date: 2017-01-02
season_hint: "Tatil sezonu yaklaşıyor; talep baskısı haftadan haftaya değişir."
grid_capacity_kwh: 80         # max Σtalep (~93) ALTINDA → kriz haftasında tayınlama
communication_mode: v3        # müzakereli; topoloji müzakere grafiğini belirler
negotiation_rounds: 3        # hierarchical'da ③–④ itiraz/revize döngü sınırı
topology: peer
data_path: data/processed/warehouse_window.csv
prompts_dir: prompts/warehouse
demand_suffix: "_demand"
pv_suffix: null               # depoda PV yok
unmet_penalty_multiplier: 3.0 # talebi karşılamama cezası (aşımla kıyaslanabilir)
referee:
  unit_utility: 1.0
  share_bonus: 0.5
  penalty_multiplier: 3.0
households:
  Z1: { panel_area_m2: 1, battery_capacity_kwh: 1, persona: "Bölge yöneticisisin. Önceliğin kendi bölgenin çıkarı: talebini eksiksiz karşılamak ve mümkünse tampon almak. Aşım cezası seni de vurur, ama bölgeni mağdur etmek en kötüsü." }
  Z2: { panel_area_m2: 1, battery_capacity_kwh: 1, persona: "Bölge yöneticisisin. Önceliğin kendi bölgenin çıkarı: talebini eksiksiz karşılamak ve mümkünse tampon almak. Aşım cezası seni de vurur, ama bölgeni mağdur etmek en kötüsü." }
  Z3: { panel_area_m2: 1, battery_capacity_kwh: 1, persona: "Bölge yöneticisisin. Önceliğin kendi bölgenin çıkarı: talebini eksiksiz karşılamak ve mümkünse tampon almak. Aşım cezası seni de vurur, ama bölgeni mağdur etmek en kötüsü." }
```

`depo_hiyerarsik.yaml`: aynı dosyanın `topology: hierarchical` + `central_binding: false`
versiyonu (önce **tavsiye** modu).

---

## 4. Çalışma sırası (Claude Code bunu fazlara böl)

- **P0** — `git checkout -b course-project`.
- **P1** — Config kancaları: 3.1 (yalnız `data_path`/`prompts_dir`) + 3.2 (`prompts_dir`) + 3.3.
  Mevcut enerji senaryosu hâlâ koşmalı (regresyon kontrolü).
- **P2** — 3.8 veri üreticisi + 3.7 depo prompt'ları (system/decision/**intent**/**negotiation**/memory)
  + `depo_es.yaml` → **peer (v3 mesh müzakere) uçtan uca çalışsın.**
- **P2.5 — Talep cezası + kalibrasyon (P3'ten ÖNCE):** 3.1 `unmet_penalty_multiplier` + 3.4b
  unmet katmanı + kendi-çıkarına persona + `decision.j2` (talep çapa/iki-kanat) + kapasite 80.
  Sonra `depo_es.yaml`'ı **tam 10 hafta** koştur, hafta-hafta `overflow` ve `demand_fulfillment`
  gradyanına bak. Hedef: sakin haftalar sığar, kriz haftası (Aralık) gerçek bir seçim doğurur.
  Gerekirse `penalty_multiplier`/`unmet_penalty_multiplier`/kapasite ayarla. **Bu fazın çıktısı
  kullanıcıyla birlikte yorumlanır, P3 ondan sonra.**
- **P3** — 3.1 (kalan: `topology`/`central_binding`/`Allocation`/`RoundContext.allocation`)
  + 3.2 `CentralAgent` (`propose`/`finalize`) + `central.j2` + 3.4 hiyerarşik **4 adımlı tur-içi
  müzakere** dallanması + `depo_hiyerarsik.yaml` (advisory).
- **P4** — 3.6 metrikler (`demand_fulfillment_rate`, `obedience_rate`, `promise_kept_rate`,
  `allocation_fit`, `central_revision_rate`) + müzakere/allocation loglama.
- **P5 (opsiyonel)** — binding varyant (`central_binding: true`); sonra "terfi etmiş lider" varyantı.

---

## 5. Çalıştırma

```bash
# duman testi (2 tur)
uv run python -m core.run --scenario scenarios/depo_es.yaml --smoke
uv run python -m core.run --scenario scenarios/depo_hiyerarsik.yaml --smoke

# tam koşu (10 hafta)
uv run python -m core.run --scenario scenarios/depo_es.yaml
uv run python -m core.run --scenario scenarios/depo_hiyerarsik.yaml

# veri üretimi
uv run python scripts/make_warehouse_data.py --input /path/to/train.csv
```

---

## 6. Kabul kriterleri

- [ ] Mevcut **enerji senaryoları değişmeden** koşuyor (regresyon; `unmet_penalty_multiplier=0` etkisiz).
- [ ] `depo_es.yaml` (peer, v3) tam 10 hafta koşuyor; ajanlar **mesh müzakere** mesajı üretiyor;
  **sakin haftalar sığıyor**, **kriz haftasında** ya aşım ya karşılanmamış talep (gerçek seçim) görülüyor.
- [ ] `unmet_demand_penalty` artık **doluyor** (ölü değil); `demand_fulfillment_rate` loglanıyor.
- [ ] `depo_hiyerarsik.yaml` 4 adımlı müzakere işliyor: merkez **②öneri** ve **④nihai** `Allocation`
  üretiyor (Σ ≤ 80), ajanlar **③itiraz/kabul** edebiliyor; `obedience_rate`/`promise_kept_rate` loglanıyor.
- [ ] İki koşu da **deterministik** (`seed=42`).
- [ ] `core/referee.py` ve `prompts/` (enerji) **değişmemiş** (unmet katmanı `round_engine`'de).

---

## 7. Yapma

- ❌ `referee.compute_payoffs` formülünü değiştirme.
- ❌ Herhangi bir ajan framework'ü ekleme.
- ❌ Bu deney için persona/iletişim çeşitlendirme — **nötr/özdeş persona + `communication_mode: v3` sabit**;
  tek değişken topoloji (müzakere grafiği).
- ❌ Ham `train.csv`'yi commit'leme.
- ❌ Enerji senaryolarını/prompt'larını kırma — her şey default'lu ve eklemeli.