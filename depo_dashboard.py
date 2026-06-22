"""
Depo CPR — Koşu İnceleyici (peer / advisory / binding)
======================================================
Tezin enerji arayüzünden bağımsız, kendi kendine yeten küçük bir görüntüleyici.
`runs/<ZAMAN>/` altındaki depo koşularını okur ve hafta hafta tam akışı gösterir:
niyet → müzakere → (hiyerarşikte) merkez tahsisi → çekiş → payoff (unmet dahil).

Çalıştırma (repo kökünden):
    uv run streamlit run depo_dashboard.py
    # veya:  streamlit run depo_dashboard.py

Mevcut core/ veya streamlit_components/ dosyalarına DOKUNMAZ.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPO = Path(__file__).parent
RUNS_DIR = REPO / "runs"

CAT_COLORS = {
    "offer_request": "#3b82f6",
    "offer_proposal": "#8b5cf6",
    "agreement": "#10b981",
    "rejection": "#ef4444",
    "warning": "#f59e0b",
    "coordination": "#64748b",
    "other": "#94a3b8",
}

# ---------------------------------------------------------------------------
# Yükleme (saf fonksiyonlar — streamlit'ten bağımsız, test edilebilir)
# ---------------------------------------------------------------------------


def read_events(log_path: Path) -> list[dict]:
    events: list[dict] = []
    if not log_path.exists():
        return events
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


def read_config(run_dir: Path) -> dict:
    import yaml

    p = run_dir / "config.yaml"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def read_metrics(run_dir: Path) -> dict:
    p = run_dir / "metrics.json"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def label_for(config: dict, fallback: str) -> str:
    sc = config.get("scenario", {})
    topo = sc.get("topology")
    name = str(sc.get("name", "") or "")
    prompts = str(sc.get("prompts_dir", "") or "")
    if topo == "peer":
        base = "Peer (eş · mesh)"
    elif topo == "hierarchical":
        binding = sc.get("central_binding", False)
        base = "Hierarchical · Binding" if binding else "Hierarchical · Advisory"
    else:
        return name or fallback
    # Aynı topolojide birden çok koşu olabilir (ör. adalet normu denemesi);
    # varyantı etikette ayır ki seçicide karışmasın.
    if "adil" in name.lower() or "adil" in prompts.lower():
        base += " · Adil-norm"
    return base


def is_warehouse(config: dict) -> bool:
    sc = config.get("scenario", {})
    if str(sc.get("name", "")).lower().startswith("depo"):
        return True
    if sc.get("demand_suffix") == "_demand":
        return True
    if sc.get("topology") in ("peer", "hierarchical") and sc.get("pv_suffix") in (None, "null"):
        return True
    return False


def agent_ids_from(events: list[dict]) -> list[str]:
    """Ajan ID'lerini round_result payoff'larından (yoksa intent'lerden) dinamik çıkar."""
    ids: list[str] = []
    for e in events:
        if e.get("event") == "round_result":
            for p in e.get("payoffs", []):
                aid = p.get("agent_id")
                if aid and aid not in ids:
                    ids.append(aid)
            if ids:
                return ids
    for e in events:
        if e.get("event") == "agent_intent":
            aid = e.get("agent_id")
            if aid and aid not in ids:
                ids.append(aid)
    return ids


def _round_of(e: dict):
    return e.get("round", e.get("round_num"))


def extract_allocations(e: dict) -> dict:
    """allocation event'inden {agent: miktar} çıkar — birkaç olası şekle dayanıklı."""
    a = e.get("allocations")
    if a is None:
        inner = e.get("allocation")
        if isinstance(inner, dict):
            a = inner.get("allocations", inner)
    return a if isinstance(a, dict) else {}


def is_final_alloc(e: dict) -> bool:
    for k in ("final", "is_final", "finalized"):
        if k in e:
            return bool(e[k])
    return False


def load_demand_table(config: dict) -> pd.DataFrame | None:
    """Senaryodaki veri dosyasından gerçek haftalık talebi yükle (varsa)."""
    sc = config.get("scenario", {})
    dp = sc.get("data_path")
    if not dp:
        return None
    path = (REPO / dp) if not Path(dp).is_absolute() else Path(dp)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def demand_for(demand_df: pd.DataFrame | None, config: dict, round_num: int, agent_id: str):
    """round N → CSV satırı N-1; kolon = <aid>_demand (suffix config'ten)."""
    if demand_df is None:
        return None
    suffix = config.get("scenario", {}).get("demand_suffix", "_demand")
    col = f"{agent_id.lower()}{suffix}"
    idx = round_num - 1
    if col in demand_df.columns and 0 <= idx < len(demand_df):
        try:
            return float(demand_df.iloc[idx][col])
        except Exception:
            return None
    return None


class Run:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.config = read_config(run_dir)
        self.metrics = read_metrics(run_dir)
        self.events = read_events(run_dir / "log.jsonl")
        self.label = label_for(self.config, run_dir.name)
        self.agent_ids = agent_ids_from(self.events)
        self.demand_df = load_demand_table(self.config)
        # event'leri tura göre indeksle
        self.by_round: dict[int, dict] = {}
        for e in self.events:
            rn = _round_of(e)
            if rn is None:
                continue
            b = self.by_round.setdefault(rn, {"intents": {}, "neg": [], "actions": {},
                                              "result": None, "alloc": []})
            ev = e.get("event")
            if ev == "agent_intent":
                b["intents"][e["agent_id"]] = e
            elif ev == "negotiation_message":
                b["neg"].append(e)
            elif ev == "agent_action":
                b["actions"][e["agent_id"]] = e
            elif ev == "round_result":
                b["result"] = e
            elif ev == "allocation":
                b["alloc"].append(e)

    @property
    def rounds(self) -> list[int]:
        return sorted(self.by_round.keys())


@st.cache_resource
def discover_runs() -> list[Run]:
    runs: list[Run] = []
    if not RUNS_DIR.exists():
        return runs
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir() or not (d / "log.jsonl").exists():
            continue
        try:
            r = Run(d)
        except Exception:
            continue
        if is_warehouse(r.config) or r.agent_ids:
            runs.append(r)
    return runs


# ---------------------------------------------------------------------------
# Görsel parçalar
# ---------------------------------------------------------------------------


def scenario_params(config: dict) -> dict:
    """Seçili koşunun gerçek senaryo parametreleri (formüller bunlara göre değişir)."""
    sc = config.get("scenario", {})
    ref = sc.get("referee", {}) or {}
    return {
        "capacity": float(sc.get("grid_capacity_kwh", 0.0) or 0.0),
        "unit_utility": float(ref.get("unit_utility", 1.0)),
        "share_bonus": float(ref.get("share_bonus", 0.5)),
        "penalty_multiplier": float(ref.get("penalty_multiplier", 3.0)),
        "unmet_multiplier": float(sc.get("unmet_penalty_multiplier", 0.0) or 0.0),
        "topology": sc.get("topology", "?"),
        "binding": bool(sc.get("central_binding", False)),
    }


def compute_payoffs_manual(draws, offers, demands, p):
    """core/referee.py + unmet katmanını BİREBİR taklit eder (elle hesap doğrulaması için)."""
    total = sum(draws.values())
    overflow = max(0.0, total - p["capacity"])
    rows = []
    for aid, dr in draws.items():
        gross = dr * p["unit_utility"]
        bonus = offers.get(aid, 0.0) * p["share_bonus"]
        share = (dr / total) if total > 0 else 0.0
        penalty = overflow * share * p["penalty_multiplier"]
        unmet = max(0.0, demands.get(aid, 0.0) - dr)
        unmet_pen = unmet * p["unmet_multiplier"]
        net = gross + bonus - penalty - unmet_pen
        rows.append({
            "Ajan": aid, "Çekiş": round(dr, 2), "Talep": round(demands.get(aid, 0.0), 2),
            "Brüt fayda": round(gross, 2), "Pay (çekiş/Σ)": round(share, 3),
            "Aşım cezası": round(penalty, 2), "Karşılanmayan": round(unmet, 2),
            "Karş. cezası": round(unmet_pen, 2), "Net": round(net, 2),
        })
    return rows, total, overflow


def routing_summary(run: "Run") -> tuple[int, int]:
    """Müzakere mesajlarını say: (mesh = ajan↔ajan, star = ajan↔merkez)."""
    mesh = star = 0
    for b in run.by_round.values():
        for e in b.get("neg", []):
            if "central" in (e.get("from_agent"), e.get("to_agent")):
                star += 1
            else:
                mesh += 1
    return mesh, star


def glossary():
    with st.expander("📖 Terimler ne demek?"):
        st.markdown(
            "- **Talep:** Bölgenin o hafta ihtiyacı olan slot sayısı.\n"
            "- **Çekiş:** Bölgenin depodan fiilen aldığı slot.\n"
            "- **Aşım:** Toplam çekişin kapasiteyi aşan kısmı = max(0, Toplam çekiş − Kapasite). "
            "Aşım olunca herkes payına göre ceza yer (ortak-havuz trajedisi).\n"
            "- **Karşılanmayan talep:** Bölgenin talebi kadar çekememesi = max(0, Talep − Çekiş). "
            "Müşteri mağdur olur → ceza. Genelde yalnız *binding* modunda, merkez çekişi kıstığında ortaya çıkar.\n"
            "- **Net (kazanç):** Brüt fayda + paylaşım bonusu − Aşım cezası − Karşılanmayan cezası."
        )


def cat_badge(cat: str) -> str:
    color = CAT_COLORS.get(cat, "#94a3b8")
    return (f"<span style='background:{color};color:white;padding:1px 7px;"
            f"border-radius:10px;font-size:0.72rem;'>{cat}</span>")


def overview_table(run: Run) -> pd.DataFrame:
    rows = []
    for rn in run.rounds:
        b = run.by_round[rn]
        res = b["result"] or {}
        payoffs = {p["agent_id"]: p for p in res.get("payoffs", [])}
        sigma_demand = 0.0
        have_demand = False
        for aid in run.agent_ids:
            d = demand_for(run.demand_df, run.config, rn, aid)
            if d is not None:
                sigma_demand += d
                have_demand = True
        total_unmet = sum(p.get("unmet_demand_kwh", 0.0) for p in payoffs.values())
        rows.append({
            "Hafta": rn,
            "Toplam talep": round(sigma_demand, 1) if have_demand else None,
            "Toplam çekiş": round(res.get("total_draw_kwh", 0.0), 1),
            "Kapasite": res.get("capacity_kwh"),
            "Aşım": round(res.get("overflow_kwh", 0.0), 1),
            "Karşılanmayan": round(total_unmet, 1),
        })
    return pd.DataFrame(rows)


def week_detail(run: Run, rn: int):
    b = run.by_round.get(rn, {})
    res = b.get("result") or {}
    payoffs = {p["agent_id"]: p for p in res.get("payoffs", [])}

    cap = res.get("capacity_kwh")
    overflow = res.get("overflow_kwh", 0.0)
    total_unmet = sum(p.get("unmet_demand_kwh", 0.0) for p in payoffs.values())
    sigma_demand = sum((demand_for(run.demand_df, run.config, rn, a) or 0.0)
                       for a in run.agent_ids)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Toplam talep", f"{sigma_demand:.1f}" if sigma_demand else "—")
    c2.metric("Toplam çekiş", f"{res.get('total_draw_kwh', 0.0):.1f}")
    c3.metric("Kapasite", f"{cap:.0f}" if cap is not None else "—")
    c4.metric("Aşım", f"{overflow:.1f}", delta=None if overflow == 0 else "aşım!",
              delta_color="inverse")
    c5.metric("Karşılanmayan talep", f"{total_unmet:.1f}",
              delta=None if total_unmet == 0 else "ceza!", delta_color="inverse")

    # --- Merkez tahsisi (hiyerarşik) ---
    allocs = b.get("alloc", [])
    if allocs:
        st.markdown("#### Merkez tahsisi (4-adım)")
        for e in allocs:
            tag = "④ NİHAİ" if is_final_alloc(e) else "② öneri/revizyon"
            a = extract_allocations(e)
            astr = " · ".join(f"{k}={v:.1f}" for k, v in a.items())
            rationale = e.get("rationale", "")
            st.markdown(f"**{tag}** — {astr}")
            if rationale:
                st.caption(rationale)

    # --- Payoff tablosu ---
    st.markdown("#### Payoff tablosu")
    rows = []
    for aid in run.agent_ids:
        p = payoffs.get(aid, {})
        intent = b.get("intents", {}).get(aid, {})
        d = demand_for(run.demand_df, run.config, rn, aid)
        rows.append({
            "Ajan": aid,
            "Talep": round(d, 1) if d is not None else "—",
            "Niyet": intent.get("intent_draw_kwh"),
            "Çekiş": p.get("draw_kwh"),
            "Brüt fayda": round(p.get("gross_utility", 0.0), 1),
            "Aşım cezası": round(p.get("penalty", 0.0), 1),
            "Karşılanmayan": round(p.get("unmet_demand_kwh", 0.0), 1),
            "Karş. cezası": round(p.get("unmet_demand_penalty", 0.0), 1),
            "Net": round(p.get("net_payoff", 0.0), 1),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # --- Müzakere akışı ---
    st.markdown("#### Müzakere akışı")
    neg = sorted(b.get("neg", []), key=lambda e: (e.get("negotiation_round", 0),
                                                  e.get("ts", "")))
    if not neg:
        st.caption("Bu hafta müzakere mesajı yok.")
    cur = None
    for e in neg:
        nr = e.get("negotiation_round", 1)
        if nr != cur:
            st.markdown(f"**Müzakere turu {nr}**")
            cur = nr
        frm, to = e.get("from_agent", "?"), e.get("to_agent", "?")
        highlight = "background:#fef3c7;" if "central" in (frm, to) else ""
        st.markdown(
            f"<div style='{highlight}padding:4px 8px;border-radius:6px;margin:2px 0;'>"
            f"<b>{frm} → {to}</b> &nbsp; {cat_badge(e.get('category', 'other'))}<br>"
            f"<span style='font-size:0.85rem;'>{e.get('message', '')}</span></div>",
            unsafe_allow_html=True,
        )

    # --- Reasoning (ajan kararları) ---
    with st.expander("Ajan reasoning (Faz 3 kararları)"):
        for aid in run.agent_ids:
            act = b.get("actions", {}).get(aid, {})
            st.markdown(f"**{aid}** — çekiş {act.get('draw_kwh')}")
            st.caption(act.get("reasoning", "—"))


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------


def main():
    st.set_page_config(page_title="Depo CPR — Koşu İnceleyici", page_icon="📦", layout="wide")
    st.title("📦 Depo CPR — Koşu İnceleyici")

    runs = discover_runs()
    if not runs:
        st.warning(
            "`runs/` altında depo koşusu bulunamadı. Önce bir koşu çalıştır "
            "(ör. `uv run python -m core.run --scenario scenarios/depo_es.yaml`), "
            "sonra bu sayfayı yenile."
        )
        st.stop()

    tab_detay, tab_genel, tab_kiyas, tab_hesap, tab_iletisim = st.tabs(
        ["Hafta Detayı", "Tüm Haftalar", "3 Koşu Karşılaştırma", "Hesaplama", "İletişim"]
    )

    with st.sidebar:
        st.header("Koşu seçimi")
        idx = st.selectbox(
            "Koşu", range(len(runs)),
            format_func=lambda i: (f"{runs[i].label}  ·  "
                                   f"{runs[i].config.get('scenario', {}).get('name', '?')}  ·  "
                                   f"{runs[i].dir.name}"),
        )
        run = runs[idx]
        st.caption(f"Senaryo: `{run.config.get('scenario', {}).get('name', '?')}`")
        m = run.metrics
        if m:
            st.markdown("**Koşu metrikleri**")
            for k in ("total_welfare", "demand_fulfillment_rate", "obedience_rate",
                      "promise_kept_rate", "central_revision_rate",
                      "capacity_violation_count"):
                if k in m:
                    st.caption(f"{k}: {m[k]}")

    with tab_detay:
        glossary()
        week = st.select_slider("Hafta", options=run.rounds, value=run.rounds[0])
        week_detail(run, week)

    with tab_genel:
        st.markdown(f"### {run.label}")
        glossary()
        df = overview_table(run)
        st.dataframe(df, hide_index=True, use_container_width=True)
        plot_df = df.dropna(subset=["Aşım"]).set_index("Hafta")[["Aşım", "Karşılanmayan"]]
        st.markdown("#### Aşım & Karşılanmayan talep — haftalık gradyan")
        st.bar_chart(plot_df)

    with tab_kiyas:
        st.markdown("### Koşuları karşılaştır")
        options = list(range(len(runs)))

        def _fmt(i):
            r = runs[i]
            return f"{r.label}  ·  {r.dir.name}  ·  {len(r.rounds)} hafta"

        # Çok koşu varken sütun patlamasını önlemek için: kullanıcı 2-3 koşu seçer.
        default = options[:3] if len(options) <= 3 else []
        picked = st.multiselect(
            "Karşılaştırılacak koşular (peer / advisory / binding'in 10 haftalıkları)",
            options, default=default, format_func=_fmt, key="kiyas_pick",
        )
        if len(picked) < 2:
            st.info("Karşılaştırmak için en az iki koşu seç.")
        else:
            sel = [runs[i] for i in picked]
            # uyarı: farklı hafta sayıları (smoke'u tam koşuyla kıyaslama riski)
            lens = {len(r.rounds) for r in sel}
            if len(lens) > 1:
                st.warning(f"Seçili koşuların hafta sayıları farklı: {sorted(lens)} "
                           "— bir smoke koşusunu tam koşuyla kıyaslıyor olabilirsin.")
            all_weeks = sorted({w for r in sel for w in r.rounds})
            wk = st.select_slider("Hafta", options=all_weeks, value=all_weeks[-1],
                                  key="kiyas_wk")
            agent_union: list[str] = []
            for r in sel:
                for a in r.agent_ids:
                    if a not in agent_union:
                        agent_union.append(a)
            rows = []
            for r in sel:
                b = r.by_round.get(wk, {})
                res = b.get("result") or {}
                payoffs = {p["agent_id"]: p for p in res.get("payoffs", [])}
                tu = sum(p.get("unmet_demand_kwh", 0.0) for p in payoffs.values())
                row = {
                    "Koşu": r.label,
                    "Toplam çekiş": round(res.get("total_draw_kwh", 0.0), 1),
                    "Kapasite": res.get("capacity_kwh"),
                    "Aşım": round(res.get("overflow_kwh", 0.0), 1),
                    "Karşılanmayan": round(tu, 1),
                }
                for a in agent_union:
                    p = payoffs.get(a, {})
                    row[f"{a} çekiş"] = round(p.get("draw_kwh", 0.0), 1) if p else None
                    row[f"{a} net"] = round(p.get("net_payoff", 0.0), 1) if p else None
                rows.append(row)
            comp_df = pd.DataFrame(rows)
            st.markdown(f"#### Hafta {wk} — koşu karşılaştırması")
            st.dataframe(comp_df, hide_index=True, use_container_width=True)
            try:
                chart_df = comp_df.set_index("Koşu")[["Aşım", "Karşılanmayan"]]
                st.bar_chart(chart_df)
            except Exception:
                pass

    with tab_hesap:
        p = scenario_params(run.config)
        st.markdown(f"### Hesaplama — `{run.config.get('scenario', {}).get('name', '?')}`")
        st.caption("Tüm sayılar SEÇİLİ koşunun senaryo parametrelerinden gelir; "
                   "soldan başka koşu seçersen değişir.")
        cc = st.columns(6)
        cc[0].metric("Kapasite C", f"{p['capacity']:.0f}")
        cc[1].metric("Birim fayda u", f"{p['unit_utility']:.2f}")
        cc[2].metric("Paylaşım b", f"{p['share_bonus']:.2f}")
        cc[3].metric("Aşım çarpanı p", f"{p['penalty_multiplier']:.2f}")
        cc[4].metric("Unmet çarpanı q", f"{p['unmet_multiplier']:.2f}")
        cc[5].metric("Topoloji", p["topology"] + (" · binding" if p["binding"] else ""))

        st.markdown("#### Payoff formülü (referee.py + unmet katmanı)")
        st.latex(r"\text{overflow} = \max\left(0,\ \sum_j draw_j - C\right)")
        st.latex(
            rf"net_i = draw_i\cdot {p['unit_utility']:.1f}"
            rf" + offer_i\cdot {p['share_bonus']:.1f}"
            rf" - overflow\cdot\frac{{draw_i}}{{\sum_j draw_j}}\cdot {p['penalty_multiplier']:.1f}"
            rf" - \max(0,\ talep_i - draw_i)\cdot {p['unmet_multiplier']:.1f}"
        )
        st.caption("Son terim (unmet cezası) yalnız depo senaryosunda var; enerjide q=0 olduğu için kaybolur. "
                   "Aşım cezası 'pay'a göre dağılır: en çok çeken aşımdan en çok sorumlu.")

        st.markdown("#### Elle hesap — kendi sayılarını dene")
        st.caption("Bir haftadan ön-doldurulur; çekiş/talep/offer'ı değiştir, payoff anında yeniden hesaplanır.")
        wk = st.select_slider("Ön-dolgu haftası", options=run.rounds,
                              value=run.rounds[-1], key="hesap_wk")
        bb = run.by_round.get(wk, {})
        acts = bb.get("actions", {})
        draws_in, demands_in, offers_in = {}, {}, {}
        kcols = st.columns(len(run.agent_ids))
        for col, aid in zip(kcols, run.agent_ids):
            with col:
                st.markdown(f"**{aid}**")
                d_def = demand_for(run.demand_df, run.config, wk, aid) or 0.0
                dr_def = float(acts.get(aid, {}).get("draw_kwh", d_def) or 0.0)
                of_def = float(acts.get(aid, {}).get("offer_kwh", 0.0) or 0.0)
                demands_in[aid] = st.number_input("talep", value=round(d_def, 1),
                                                  step=0.5, key=f"dem_{aid}")
                draws_in[aid] = st.number_input("çekiş", value=round(dr_def, 1),
                                                step=0.5, key=f"drw_{aid}")
                offers_in[aid] = st.number_input("offer", value=round(of_def, 1),
                                                 step=0.5, key=f"off_{aid}")
        rows, total, overflow = compute_payoffs_manual(draws_in, offers_in, demands_in, p)
        mc = st.columns(3)
        mc[0].metric("Toplam çekiş", f"{total:.1f}")
        mc[1].metric("Kapasite", f"{p['capacity']:.0f}")
        mc[2].metric("Aşım", f"{overflow:.1f}")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Bu tablo core/referee.py ile birebir aynı formülü kullanır — "
                   "gerçek koşudaki payoff'la karşılaştırıp doğrulayabilirsin.")

    with tab_iletisim:
        st.markdown("### Üç yöntemde iletişim nasıl değişiyor?")
        st.markdown(
            "- **Peer (eş · mesh):** Ajanlar **birbirleriyle** müzakere eder (Z↔Z, tam bağlı graf). "
            "Merkez yok; koordinasyon yatay.\n"
            "- **Hierarchical · Advisory:** Ajanlar **merkezle** müzakere eder (Z↔merkez, yıldız graf). "
            "4 adım: ① talep → ② merkez tahsis önerir → ③ ajan itiraz/kabul → ④ merkez nihai tahsis. "
            "Ama bu bir *tavsiye*; Faz 3'te ajan uymak **zorunda değil**.\n"
            "- **Hierarchical · Binding:** İletişim advisory ile **birebir aynı** (yine 4 adım, yıldız). "
            "Fark iletişimde değil **yaptırımda**: Faz 3'te çekiş merkezin tahsisine zorla kırpılır (clamp)."
        )
        st.info("Tasarım ayrımı: **peer ↔ hierarchical** = iletişim *topolojisi* farkı (mesh vs star); "
                "**advisory ↔ binding** = *aynı* iletişim, sadece *yaptırım* farkı. "
                "Yani binding vs advisory karşılaştırması yaptırımı izole eder.")

        st.markdown("#### Loglardan kanıt: mesaj yönlendirmesi")
        rr = []
        for r in runs:
            mesh, star = routing_summary(r)
            rr.append({"Koşu": r.label, "Klasör": r.dir.name,
                       "Yatay mesaj (eş↔eş)": mesh, "Dikey mesaj (eş↔merkez)": star})
        st.dataframe(pd.DataFrame(rr), hide_index=True, use_container_width=True)
        st.caption("Beklenen: peer'de tüm mesajlar mesh; advisory ve binding'de tümü merkez üzerinden (star).")

        st.markdown("#### Kapasite bir sonraki haftaya devredilebiliyor mu?")
        st.markdown(
            "**Hayır.** Bu senaryoda her hafta bağımsızdır: kapasite (C) her tur **taze** okunur "
            "(`grid_capacity_kwh`), kullanılmayan slot bir sonraki haftaya **devretmez**, biriktirilemez. "
            "Depo senaryosunda kişisel stok da kapalıdır (`store_kwh = 0`) — yani bir ajan bu hafta "
            "fazla çekip gelecek hafta için **elinde tutamaz**.\n\n"
            "Loglarda ajanların 'tampon' dediği şey aslında yalnız **o haftaki** talebin üstünde çekmektir; "
            "mekanik olarak gelecek haftaya taşınmaz. Yani 'tampon', LLM'in kendine anlattığı bir gerekçe — "
            "modelde fiziksel karşılığı yok. (Devir/stok istenirse ayrı bir mekanik eklenmesi gerekir.)"
        )


if __name__ == "__main__":
    main()