# =============================================================================
# dashboard.py — PowerBI Model Evaluation Dashboard
# Streamlit Dashboard — 8 tabs, auto-refresh every 30s, dark/light theme toggle
#
# FIXES applied:
#   FIX-1  load_detail() now tries both "groq" and "grok" filenames so that
#          results stored under the old "grok" key are still found. Previously
#          load_detail("grok") opened results_grok.json (doesn't exist) and
#          returned {}, making ALL sub-metric charts and classification charts
#          show 0.0%.
#   FIX-2  tab_prompt_explorer now imports from prompts_v2 (matching
#          run_evaluation.py). Falls back to prompts if prompts_v2 missing.
#   FIX-3  get_clf() and get_sub_scores() previously read from summary-level
#          cached data which was computed from the broken scorer (bug was in
#          scorer.py). Both functions now always re-compute from scored_results
#          in the detail JSON so fresh runs produce accurate charts.
# =============================================================================

import os
import json
import math
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from config import (
    COMBINED_JSON, RESULTS_DIR, MODEL_LABELS, MODEL_COLORS,
    ACTIVE_MODEL, LLAMA_SERVER_COMMANDS, RAGAS_METRICS,
    CLASSIFICATION_FORMULAS,
)

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="PowerBI Model Evaluation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# THEME
# =============================================================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True


def apply_theme():
    dm = st.session_state.dark_mode
    if dm:
        bg="0E1117";cbg="1E2530";txt="FAFAFA";sub="AAAAAA";brd="2D3748";hdr="4FC3F7"
        ok_b="1A3A2A";ok_e="10B981";ok_t="6EE7B7"
        al_b="3A1A1A";al_e="EF4444";al_t="FCA5A5"
        wn_b="3A2E1A";wn_e="F59E0B";wn_t="FCD34D"
        fm_b="1A2535";fm_e="4FC3F7";fm_t="90CAF9"
        sg="10B981";sw="F59E0B";sb="EF4444"
    else:
        bg="FFFFFF";cbg="F8FAFC";txt="1A1A2E";sub="595959";brd="E2E8F0";hdr="1F4E79"
        ok_b="D1FAE5";ok_e="10B981";ok_t="065F46"
        al_b="FEE2E2";al_e="EF4444";al_t="991B1B"
        wn_b="FEF3C7";wn_e="F59E0B";wn_t="92400E"
        fm_b="EBF4FB";fm_e="1F4E79";fm_t="1F4E79"
        sg="059669";sw="D97706";sb="DC2626"

    st.markdown(f"""<style>
    .stApp{{background-color:#{bg};color:#{txt}}}
    .main-header{{font-size:2rem;font-weight:700;color:#{hdr};margin-bottom:.2rem}}
    .sub-header{{font-size:1rem;color:#{sub};margin-bottom:1.5rem}}
    .ph{{font-size:1.2rem;font-weight:600;color:#{hdr};border-bottom:2px solid #{brd};
         padding-bottom:.3rem;margin-bottom:1rem}}
    .ok-box{{background:#{ok_b};border-left:4px solid #{ok_e};color:#{ok_t};
             padding:8px 12px;border-radius:4px;margin:4px 0;font-size:.85rem}}
    .alert-box{{background:#{al_b};border-left:4px solid #{al_e};color:#{al_t};
                padding:8px 12px;border-radius:4px;margin:4px 0;font-size:.85rem}}
    .warn-box{{background:#{wn_b};border-left:4px solid #{wn_e};color:#{wn_t};
               padding:8px 12px;border-radius:4px;margin:4px 0;font-size:.85rem}}
    .formula-box{{background:#{fm_b};border-left:4px solid #{fm_e};color:#{fm_t};
                  padding:6px 12px;border-radius:4px;margin:4px 0 10px 0;
                  font-size:.78rem;font-family:monospace}}
    .score-good{{color:#{sg};font-weight:700}}
    .score-warn{{color:#{sw};font-weight:700}}
    .score-bad{{color:#{sb};font-weight:700}}
    div[data-testid="metric-container"]{{background:#{cbg};border:1px solid #{brd};
        border-radius:8px;padding:8px 12px}}
    </style>""", unsafe_allow_html=True)


apply_theme()

st.markdown(
    "<script>setTimeout(function(){window.location.reload();},30000);</script>",
    unsafe_allow_html=True,
)

PLOT_CFG = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")


# =============================================================================
# DATA LOADERS
# =============================================================================

@st.cache_data(ttl=30)
def load_combined():
    if not os.path.exists(COMBINED_JSON): return {}
    with open(COMBINED_JSON,"r",encoding="utf-8") as f:
        try: return json.load(f)
        except: return {}


@st.cache_data(ttl=30)
def load_obs():
    p = f"{RESULTS_DIR}/observability_all.json"
    if not os.path.exists(p): return {}
    with open(p,"r",encoding="utf-8") as f:
        try: return json.load(f)
        except: return {}


# FIX-1: tries both groq and grok filenames so old results are always found
_GROQ_ALIASES = {"groq": "grok", "grok": "groq"}

def load_detail(mk):
    """
    Load results_{mk}.json. If not found and mk is groq/grok, also tries
    the alias (e.g. results_grok.json when mk="groq" and vice-versa).
    """
    primary = f"{RESULTS_DIR}/results_{mk}.json"
    if os.path.exists(primary):
        with open(primary,"r",encoding="utf-8") as f:
            try: return json.load(f)
            except: return {}

    # FIX-1: try alias
    alias = _GROQ_ALIASES.get(mk)
    if alias:
        fallback = f"{RESULTS_DIR}/results_{alias}.json"
        if os.path.exists(fallback):
            with open(fallback,"r",encoding="utf-8") as f:
                try: return json.load(f)
                except: return {}
    return {}


def sf(v, d=0.0):
    try:
        f = float(v) if v is not None else d
        return d if (math.isnan(f) or math.isinf(f)) else f
    except: return d


def safe_str(v):
    """Convert any value to string safely — dicts, lists, None all handled."""
    if v is None: return ""
    if isinstance(v, (dict, list)): return json.dumps(v, indent=2)
    return str(v)


def score_color_class(s):
    return "score-good" if s >= 70 else "score-warn" if s >= 45 else "score-bad"


# =============================================================================
# DATA HELPERS
# =============================================================================

def get_sub_scores(mk, pillar_key, sub_keys):
    """
    Average sub-scores from detail JSON scored_results.
    FIX-3: Always reads from scored_results (not cached summary) so that
    fresh runs with the fixed scorer produce accurate values.
    Only uses prompts where pillar_score_pct is not None (applicable prompts).
    """
    detail  = load_detail(mk)
    scored  = detail.get("scored_results", [])

    totals = {k: 0.0 for k in sub_keys}
    counts = {k: 0   for k in sub_keys}

    for r in scored:
        pd_  = r.get(f"{pillar_key}_scores", {})
        pct  = pd_.get("pillar_score_pct")
        if pct is None:
            continue
        sub = pd_.get("sub_scores", {})
        for k in sub_keys:
            val = sub.get(k)
            if val is not None:
                totals[k] += sf(val)
                counts[k] += 1

    return {k: round(totals[k] / counts[k], 3) if counts[k] > 0 else 0.0
            for k in sub_keys}


def get_clf(mk, clf_key):
    """
    Get classification scores for a pillar — ONLY from applicable prompts.
    FIX-3: Always re-computes from scored_results, never trusts old summary.
    """
    detail  = load_detail(mk)
    scored  = detail.get("scored_results", [])
    km      = {"DAX": "dax", "M_QUERY": "mquery", "Visual": "visual"}
    pfx     = km.get(clf_key, clf_key.lower())
    metrics = ["precision", "recall", "f1_score", "accuracy"]
    totals  = {m: 0.0 for m in metrics}
    counts  = {m: 0   for m in metrics}

    for r in scored:
        pillar_data = r.get(f"{pfx}_scores", {})
        if pillar_data.get("pillar_score_pct") is None:
            continue
        cd = pillar_data.get("classification", {})
        for m in metrics:
            v = cd.get(m)
            if v is not None:
                totals[m] += sf(v)
                counts[m] += 1

    return {m: round(totals[m] / counts[m], 3) if counts[m] > 0 else 0.0
            for m in metrics}


def get_per_prompt(data, mk):
    """Get per_prompt list, patching mquery_pct and visual_pct from scored_results."""
    summary = data.get(mk, {})
    per     = summary.get("per_prompt", [])
    if not per:
        detail = load_detail(mk)
        summ   = detail.get("summary", {})
        per    = summ.get("per_prompt", [])

    detail    = load_detail(mk)
    scored    = detail.get("scored_results", [])
    mq_map    = {r.get("prompt_id",""): r.get("mquery_scores",{}).get("pillar_score_pct")
                 for r in scored}
    vis_map   = {r.get("prompt_id",""): r.get("visual_scores",{}).get("pillar_score_pct")
                 for r in scored}

    patched = []
    for pp in per:
        pp2 = dict(pp)
        pid = pp2.get("prompt_id","")
        if "mquery_pct" not in pp2 or pp2.get("mquery_pct") is None:
            pp2["mquery_pct"] = mq_map.get(pid)
        if "visual_pct" not in pp2 or pp2.get("visual_pct") is None:
            pp2["visual_pct"] = vis_map.get(pid)
        patched.append(pp2)
    return patched


# =============================================================================
# CHART HELPERS
# =============================================================================

def radar_chart(data):
    cats = ["DAX","M-Query","Visual","RAGAS","DAX"]
    fig  = go.Figure()
    for mk,s in data.items():
        ps   = s.get("pillar_scores",{})
        vals = [sf(ps.get("DAX",0))*100,
                sf(ps.get("M_QUERY",ps.get("M-Query",0)))*100,
                sf(ps.get("Visual",0))*100,
                sf(ps.get("RAGAS",0))*100,
                sf(ps.get("DAX",0))*100]
        fig.add_trace(go.Scatterpolar(r=vals,theta=cats,fill="toself",
            name=MODEL_LABELS.get(mk,mk),line_color=MODEL_COLORS.get(mk,"#888"),
            fillcolor=MODEL_COLORS.get(mk,"#888"),opacity=0.4))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,100])),
        showlegend=True,height=420,title="4-Pillar Radar",
        margin=dict(t=50,b=40,l=20,r=20),
        legend=dict(orientation="h",yanchor="bottom",y=-0.25),**PLOT_CFG)
    return fig


def bar3(data, pkey, title):
    mk_ = list(data.keys())
    vals= [sf(data[m].get("pillar_scores",{}).get(pkey,0))*100 for m in mk_]
    fig = go.Figure(go.Bar(x=[MODEL_LABELS.get(m,m) for m in mk_],y=vals,
        marker_color=[MODEL_COLORS.get(m,"#888") for m in mk_],
        text=[f"{v:.1f}%" for v in vals],textposition="outside"))
    fig.update_layout(title=dict(text=title,font=dict(size=13)),
        yaxis=dict(range=[0,115]),height=300,margin=dict(t=40,b=20,l=10,r=10),**PLOT_CFG)
    return fig


def line_prompt(data, key, title):
    fig = go.Figure()
    for mk,s in data.items():
        per    = get_per_prompt(data,mk)
        x_vals = [p["prompt_id"] for p in per if p.get(key) is not None]
        y_vals = [sf(p[key])     for p in per if p.get(key) is not None]
        if not x_vals: continue
        fig.add_trace(go.Scatter(x=x_vals,y=y_vals,mode="lines+markers",
            name=MODEL_LABELS.get(mk,mk),
            line=dict(color=MODEL_COLORS.get(mk,"#888"),width=2),marker=dict(size=8)))
    fig.update_layout(title=dict(text=title,font=dict(size=13)),
        yaxis=dict(range=[0,110]),height=320,
        legend=dict(orientation="h",yanchor="bottom",y=-0.3),
        margin=dict(t=40,b=60,l=20,r=20),**PLOT_CFG)
    return fig


def simple_bar(mk_list, values, title, uk=""):
    fig = go.Figure(go.Bar(x=[MODEL_LABELS.get(m,m) for m in mk_list],
        y=[v*100 for v in values],
        marker_color=[MODEL_COLORS.get(m,"#888") for m in mk_list],
        text=[f"{v*100:.1f}%" for v in values],textposition="outside"))
    fig.update_layout(title=dict(text=title,font=dict(size=13)),
        yaxis=dict(range=[0,115]),height=270,margin=dict(t=40,b=10,l=10,r=10),**PLOT_CFG)
    return fig


def formula(k):
    st.markdown(f'<div class="formula-box">{CLASSIFICATION_FORMULAS.get(k,"")}</div>',
                unsafe_allow_html=True)


def clf_section(data, clf_key, label):
    st.markdown("---")
    st.markdown(f'<div class="ph">📐 {label} — Precision · Recall · F1 · Accuracy</div>',
                unsafe_allow_html=True)
    mk_  = list(data.keys())
    # FIX-3: get_clf now always reads from scored_results
    clf_ = {mk: get_clf(mk, clf_key) for mk in mk_}
    for row_metrics, cols_obj in [
        ([("precision","Precision"),("recall","Recall")], st.columns(2)),
        ([("f1_score","F1 Score"),("accuracy","Accuracy")], st.columns(2)),
    ]:
        for col,(metric,lbl) in zip(cols_obj, row_metrics):
            with col:
                vals = [clf_[mk].get(metric,0) for mk in mk_]
                st.plotly_chart(simple_bar(mk_,vals,lbl),
                    use_container_width=True, key=f"clf_{clf_key}_{metric}")
                formula(metric)


# =============================================================================
# SIDEBAR
# =============================================================================

def sidebar(data):
    with st.sidebar:
        st.markdown("## ⚙️ Config")
        dark_lbl = "☀️ Light Mode" if st.session_state.dark_mode else "🌙 Dark Mode"
        if st.button(dark_lbl, use_container_width=True):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()
        st.markdown("---")
        st.info(f"**Active:** {MODEL_LABELS.get(ACTIVE_MODEL,ACTIVE_MODEL)}")
        st.markdown("---")
        st.markdown("**Models Evaluated**")
        shown = set()
        for m in ["q2k","q6k","groq","grok"]:
            if m in data:
                lbl = MODEL_LABELS.get(m,m)
                if lbl not in shown:
                    shown.add(lbl)
                    pct = data[m].get("overall_pct",0)
                    lat = data[m].get("avg_latency_ms",0)
                    st.success(f"✅ {lbl}\n{pct}% | {lat:.0f}ms")
        for m in ["q2k","q6k","groq"]:
            lbl = MODEL_LABELS.get(m,m)
            if lbl not in shown: st.warning(f"⬜ {lbl} — not run")
        st.markdown("---")
        with st.expander("Q2_K server cmd"):
            st.code(LLAMA_SERVER_COMMANDS.get("q2k",""),language="bash")
        with st.expander("Q6_K server cmd"):
            st.code(LLAMA_SERVER_COMMANDS.get("q6k",""),language="bash")
        st.markdown("---")
        if st.button("🔄 Refresh Now",use_container_width=True):
            st.cache_data.clear(); st.rerun()
        st.caption("⏱ Auto-refreshes every 30s")


# =============================================================================
# TAB 1 — OVERVIEW
# =============================================================================

def tab_overview(data):
    st.markdown('<div class="ph">📊 Overall Comparison</div>',unsafe_allow_html=True)
    if not data: st.info("No results yet. Run the evaluation first."); return

    header = "<tr><td><b>Model</b></td>"
    for mk in data:
        c = MODEL_COLORS.get(mk,"#888")
        header += f'<td style="border-left:4px solid {c};padding-left:8px"><b>{MODEL_LABELS.get(mk,mk)}</b></td>'
    header += "</tr>"

    rows_html = ""
    metrics_config = [
        ("Overall",  None,       False),
        ("DAX",      "DAX",      True),
        ("M-Query",  "M_QUERY",  True),
        ("Visual",   "Visual",   True),
        ("RAGAS",    "RAGAS",    True),
        ("Latency",  None,       False),
    ]
    for row_lbl, ps_key, is_pillar in metrics_config:
        row = f"<tr><td><b>{row_lbl}</b></td>"
        for mk in data:
            s  = data[mk]
            ps = s.get("pillar_scores",{})
            if row_lbl == "Overall":
                val  = sf(s.get("overall_pct",0))
                disp = f'<span class="{score_color_class(val)}">{val:.1f}%</span>'
            elif row_lbl == "Latency":
                val  = sf(s.get("avg_latency_ms",0))
                disp = f"<code>{val:.0f}ms</code>"
            else:
                val  = sf(ps.get(ps_key,0))*100
                disp = f'<span class="{score_color_class(val)}">{val:.1f}%</span>'
            row += f"<td>{disp}</td>"
        row += "</tr>"
        rows_html += row

    st.markdown(
        f'<table style="width:100%;border-collapse:collapse;margin-bottom:20px">'
        f'<thead style="border-bottom:2px solid #BDD7EE">{header}</thead>'
        f'<tbody>{rows_html}</tbody></table>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    c1,c2 = st.columns([3,2])
    with c1:
        st.plotly_chart(radar_chart(data),use_container_width=True,key="ov_radar")
    with c2:
        mk_ = list(data.keys())
        fig = go.Figure(go.Bar(
            x=[MODEL_LABELS.get(m,m) for m in mk_],
            y=[data[m].get("avg_latency_ms",0) for m in mk_],
            marker_color=[MODEL_COLORS.get(m,"#888") for m in mk_],
            text=[f"{data[m].get('avg_latency_ms',0):.0f}ms" for m in mk_],
            textposition="outside"))
        fig.update_layout(title="Avg Latency (ms)",height=300,
            margin=dict(t=40,b=20,l=10,r=10),**PLOT_CFG)
        st.plotly_chart(fig,use_container_width=True,key="ov_lat")

    st.markdown("---")
    st.markdown('<div class="ph">Per-Prompt Overall Scores</div>',unsafe_allow_html=True)
    fig2 = go.Figure()
    for mk,s in data.items():
        per = get_per_prompt(data,mk)
        if not per: continue
        fig2.add_trace(go.Bar(name=MODEL_LABELS.get(mk,mk),
            x=[p["prompt_id"] for p in per],
            y=[sf(p.get("overall_pct")) for p in per],
            marker_color=MODEL_COLORS.get(mk,"#888")))
    fig2.update_layout(barmode="group",yaxis=dict(range=[0,115]),height=380,
        legend=dict(orientation="h",yanchor="bottom",y=-0.25),
        margin=dict(t=20,b=60,l=20,r=20),**PLOT_CFG)
    st.plotly_chart(fig2,use_container_width=True,key="ov_pp")


# =============================================================================
# TAB 2 — DAX
# =============================================================================

def tab_dax(data):
    st.markdown('<div class="ph">🔷 DAX Pillar</div>',unsafe_allow_html=True)
    if not data: st.info("No results."); return
    c1,c2=st.columns(2)
    with c1: st.plotly_chart(bar3(data,"DAX","DAX Pillar — All Models"),use_container_width=True,key="dax_p")
    with c2: st.plotly_chart(line_prompt(data,"dax_pct","DAX Score per Prompt"),use_container_width=True,key="dax_l")
    st.markdown("**Sub-Metrics**")
    sk=["dax_syntax_pass","hallucination_rate","function_correctness","pass_at_1"]
    sl=["Syntax Pass","Hallucination Rate","Function Correctness","Pass@1"]
    mk_=list(data.keys())
    # FIX-3: get_sub_scores now reads from scored_results
    subs={mk:get_sub_scores(mk,"dax",sk) for mk in mk_}
    cols=st.columns(2)
    for i,(k,lbl) in enumerate(zip(sk,sl)):
        with cols[i%2]:
            st.plotly_chart(simple_bar(mk_,[subs[mk].get(k,0) for mk in mk_],lbl),
                use_container_width=True,key=f"dax_s_{k}")
    clf_section(data,"DAX","DAX")


# =============================================================================
# TAB 3 — M-QUERY
# =============================================================================

def tab_mquery(data):
    st.markdown('<div class="ph">🔗 M-Query Pillar</div>',unsafe_allow_html=True)
    if not data: st.info("No results."); return

    has_mq = any(
        any(pp.get("mquery_pct") is not None for pp in get_per_prompt(data,mk))
        for mk in data
    )
    if not has_mq:
        st.warning(
            "⚠️ **M-Query scores show 0% for all models.**  \n"
            "P04 and P05 responses may have failed due to a rate-limit (429).  \n\n"
            "**Fix:** Re-run the evaluation — the pipeline now retries 429 errors automatically:  \n"
            "```\npython run_evaluation.py\n```"
        )

    c1,c2=st.columns(2)
    with c1: st.plotly_chart(bar3(data,"M_QUERY","M-Query Pillar — All Models"),use_container_width=True,key="mq_p")
    with c2: st.plotly_chart(line_prompt(data,"mquery_pct","M-Query Score per Prompt"),use_container_width=True,key="mq_l")

    st.markdown("**Sub-Metrics**")
    sk=["mquery_structure_pass","source_step_present","error_handling_present","step_completeness"]
    sl=["let…in Structure","Source Step Present","try…otherwise Error Handling","Step Completeness"]
    mk_=list(data.keys())
    subs={mk:get_sub_scores(mk,"mquery",sk) for mk in mk_}
    cols=st.columns(2)
    for i,(k,lbl) in enumerate(zip(sk,sl)):
        with cols[i%2]:
            st.plotly_chart(simple_bar(mk_,[subs[mk].get(k,0) for mk in mk_],lbl),
                use_container_width=True,key=f"mq_s_{k}")

    st.markdown("---")
    st.markdown("**M-Query Responses — P04 & P05**")
    for pid in ["P04","P05"]:
        st.markdown(f"**{pid}**")
        cols=st.columns(len(data))
        for i,(mk,_) in enumerate(data.items()):
            with cols[i]:
                st.caption(MODEL_LABELS.get(mk,mk))
                detail=load_detail(mk)
                raw=detail.get("responses",{}).get(pid,"_No response_")
                resp=safe_str(raw)
                st.code(resp[:500]+("..." if len(resp)>500 else ""),language="plaintext")
    clf_section(data,"M_QUERY","M-Query")


# =============================================================================
# TAB 4 — VISUAL
# =============================================================================

def tab_visual(data):
    st.markdown('<div class="ph">🎨 Visual Pillar</div>',unsafe_allow_html=True)
    if not data: st.info("No results."); return
    mk_=list(data.keys())
    c1,c2=st.columns(2)
    with c1: st.plotly_chart(bar3(data,"Visual","Visual Pillar — All Models"),use_container_width=True,key="vis_p")
    with c2: st.plotly_chart(line_prompt(data,"visual_pct","Visual Score per Prompt"),use_container_width=True,key="vis_l")

    st.markdown("**Sub-Metrics**")
    sk=["visual_type_accuracy","field_binding_correct","json_structure_valid","has_color_rules","has_tooltip_config"]
    sl=["Type Accuracy","Field Binding","JSON Valid","Color Rules","Tooltip Config"]
    # FIX-3: get_sub_scores reads from scored_results
    subs={mk:get_sub_scores(mk,"visual",sk) for mk in mk_}
    cols=st.columns(2)
    for i,(k,lbl) in enumerate(zip(sk,sl)):
        with cols[i%2]:
            st.plotly_chart(simple_bar(mk_,[subs[mk].get(k,0) for mk in mk_],lbl),
                use_container_width=True,key=f"vis_s_{k}")

    st.markdown("---")
    st.markdown("**Per-Prompt Visual Scores**")
    rows=[]
    for mk in mk_:
        detail=load_detail(mk); scored=detail.get("scored_results",[])
        for r in scored:
            vs=r.get("visual_scores",{}); pct=vs.get("pillar_score_pct")
            if pct is None: continue
            sub=vs.get("sub_scores",{})
            rows.append({
                "Model"  :MODEL_LABELS.get(mk,mk),
                "Prompt" :r.get("prompt_id",""),
                "Visual %":f"{sf(pct):.1f}%",
                "Type Acc":f"{sf(sub.get('visual_type_accuracy'))*100:.0f}%",
                "Field"   :f"{sf(sub.get('field_binding_correct'))*100:.0f}%",
                "JSON"    :f"{sf(sub.get('json_structure_valid'))*100:.0f}%",
                "Colors"  :"✅" if sf(sub.get("has_color_rules"))>0.5 else "❌",
                "Tooltip" :"✅" if sf(sub.get("has_tooltip_config"))>0.5 else "❌",
            })
    if rows: st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    else: st.info("No visual-scored prompts found. Re-run the evaluation.")

    st.markdown("---")
    st.markdown("**Visual JSON Responses — P08 & P09**")
    for pid in ["P08","P09"]:
        st.markdown(f"**{pid}**")
        cols=st.columns(len(data))
        for i,(mk,_) in enumerate(data.items()):
            with cols[i]:
                st.caption(MODEL_LABELS.get(mk,mk))
                detail=load_detail(mk)
                raw=detail.get("responses",{}).get(pid,"_No response_")
                resp=safe_str(raw)
                clean=resp.strip()
                if clean.startswith("```"):
                    lines=clean.split("\n")
                    clean="\n".join(lines[1:-1] if lines[-1].strip()=="```" else lines[1:])
                try:
                    parsed=json.loads(clean)
                    st.code(json.dumps(parsed,indent=2),language="json")
                except:
                    st.code(resp[:600]+("..." if len(resp)>600 else ""),language="json")
    clf_section(data,"Visual","Visual")


# =============================================================================
# TAB 5 — RAGAS
# =============================================================================

def tab_ragas(data):
    st.markdown('<div class="ph">🧠 RAGAS Pillar</div>',unsafe_allow_html=True)
    if not data: st.info("No results."); return
    c1,c2=st.columns(2)
    with c1: st.plotly_chart(bar3(data,"RAGAS","RAGAS Pillar — All Models"),use_container_width=True,key="rg_p")
    with c2: st.plotly_chart(line_prompt(data,"ragas_pct","RAGAS Score per Prompt"),use_container_width=True,key="rg_l")
    st.markdown("**RAGAS Sub-Scores**")
    labels={"faithfulness":"Faithfulness","answer_relevancy":"Answer Relevancy",
            "answer_correctness":"Answer Correctness","context_recall":"Context Recall"}
    mk_=list(data.keys()); cols=st.columns(2)
    for i,(k,lbl) in enumerate(labels.items()):
        with cols[i%2]:
            vals=[sf(data[m].get("ragas_sub_scores",{}).get(k,0)) for m in mk_]
            st.plotly_chart(simple_bar(mk_,vals,lbl),use_container_width=True,key=f"rg_s_{k}")
    st.markdown("---")
    st.markdown("**Per-Prompt RAGAS Scores**")
    rows=[]
    for mk in mk_:
        for pp in get_per_prompt(data,mk):
            rows.append({"Model":MODEL_LABELS.get(mk,mk),
                         "Prompt":pp.get("prompt_id",""),
                         "RAGAS %":f"{sf(pp.get('ragas_pct')):.1f}%"})
    if rows: st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)


# =============================================================================
# TAB 6 — OBSERVABILITY
# =============================================================================

def tab_observability(obs_data):
    st.markdown('<div class="ph">📡 Observability & Monitoring</div>',unsafe_allow_html=True)
    if not obs_data:
        st.warning("No observability data yet.")
        st.info("Run `python run_evaluation.py` — observability data is saved automatically.")
        return

    sel  =st.selectbox("Model",list(obs_data.keys()),format_func=lambda x:MODEL_LABELS.get(x,x))
    obs  =obs_data[sel]; color=MODEL_COLORS.get(sel,"#3B82F6")

    st.markdown("### 🖥️ Infrastructure")
    c1,c2,c3,c4=st.columns(4)
    with c1:
        v=obs.get("avg_vram_gb"); mx=obs.get("max_vram_gb")
        st.metric("GPU VRAM Avg",f"{v:.2f} GB" if v else "N/A",delta=f"Max:{mx} GB",delta_color="inverse")
        ok=not(mx and mx>7.5)
        st.markdown(f'<div class="{"ok-box" if ok else "alert-box"}">{"🟢 OK" if ok else "🔴 ALERT"} — >7.5 GB</div>',unsafe_allow_html=True)
    with c2:
        lat=obs.get("avg_latency_ms",0); mx=obs.get("max_latency_ms",0)
        st.metric("Avg Latency",f"{lat:.0f}ms",delta=f"Max:{mx:.0f}ms",delta_color="inverse")
        ok=mx<=5000
        st.markdown(f'<div class="{"ok-box" if ok else "alert-box"}">{"🟢 OK" if ok else "🔴 ALERT"} — >5s</div>',unsafe_allow_html=True)
    with c3:
        cpu=obs.get("avg_cpu_percent"); mx=obs.get("max_cpu_percent")
        st.metric("CPU Utilisation",f"{cpu:.1f}%" if cpu else "N/A",delta=f"Max:{mx}%",delta_color="inverse")
        ok=not(cpu and cpu>90)
        st.markdown(f'<div class="{"ok-box" if ok else "alert-box"}">{"🟢 OK" if ok else "🔴 ALERT"} — >90%</div>',unsafe_allow_html=True)
    with c4:
        w=obs.get("avg_gpu_watts")
        st.metric("GPU Power Draw",f"{w:.1f}W" if w else "N/A")
        st.markdown('<div class="ok-box">📊 LOG — cost tracking</div>',unsafe_allow_html=True)

    per=obs.get("per_sample",[])
    if per:
        cl,cr=st.columns(2)
        with cl:
            fig=go.Figure(go.Bar(x=[s["prompt_id"] for s in per],y=[s["latency_ms"] for s in per],
                marker_color=["#EF4444" if s["latency_ms"]>5000 else color for s in per],
                text=[f"{s['latency_ms']}ms" for s in per],textposition="outside"))
            fig.add_hline(y=5000,line_dash="dash",line_color="red",annotation_text="5s")
            fig.update_layout(title="Latency per Prompt",height=300,
                margin=dict(t=40,b=20,l=20,r=20),**PLOT_CFG)
            st.plotly_chart(fig,use_container_width=True,key=f"obs_lat_{sel}")
        with cr:
            vrams=[s.get("vram_gb") or 0 for s in per]
            if any(vrams):
                fig2=go.Figure(go.Bar(x=[s["prompt_id"] for s in per],y=vrams,
                    marker_color=["#EF4444" if v>7.5 else color for v in vrams],
                    text=[f"{v:.1f}GB" for v in vrams],textposition="outside"))
                fig2.add_hline(y=7.5,line_dash="dash",line_color="red",annotation_text="7.5GB")
                fig2.update_layout(title="VRAM per Prompt",yaxis=dict(range=[0,9]),height=300,
                    margin=dict(t=40,b=20,l=20,r=20),**PLOT_CFG)
                st.plotly_chart(fig2,use_container_width=True,key=f"obs_vram_{sel}")
            else:
                st.info("VRAM: N/A (pynvml needed for local GPU; N/A for API models)")

    st.markdown("---"); st.markdown("### 🔧 Pipeline Quality")
    c1,c2=st.columns(2)
    with c1:
        er=obs.get("empty_rate_pct",0)
        st.metric("Empty Output Rate",f"{er:.1f}%",delta=f"{obs.get('empty_count',0)} prompts")
        ok=er<=2
        st.markdown(f'<div class="{"ok-box" if ok else "alert-box"}">{"🟢 OK" if ok else "🔴 ALERT"} — >2%</div>',unsafe_allow_html=True)
    with c2:
        tr=obs.get("truncated_rate_pct",0); warn=tr>5; crit=tr>15
        st.metric("Truncated Rate",f"{tr:.1f}%",delta=f"{obs.get('truncated_count',0)} prompts")
        cls="alert-box" if crit else "warn-box" if warn else "ok-box"
        msg="🔴 ALERT" if crit else "🟡 WARN" if warn else "🟢 OK"
        st.markdown(f'<div class="{cls}">{msg} — >15%</div>',unsafe_allow_html=True)

    alerts=obs.get("alert_list",[])
    st.markdown("---")
    if alerts:
        st.markdown("**⚠️ Alerts**")
        for a in alerts: st.markdown(f'<div class="alert-box">⚠ {a}</div>',unsafe_allow_html=True)
    else:
        st.markdown('<div class="ok-box">🟢 No alerts fired — all within thresholds</div>',unsafe_allow_html=True)

    if len(obs_data)>1:
        st.markdown("---"); st.markdown("### Multi-Model Comparison")
        rows=[{"Model":MODEL_LABELS.get(mk,mk),
               "Avg Latency(ms)":o.get("avg_latency_ms",0),
               "Max VRAM(GB)":o.get("max_vram_gb","N/A"),
               "Avg CPU%":o.get("avg_cpu_percent","N/A"),
               "Empty%":o.get("empty_rate_pct",0),
               "Truncated%":o.get("truncated_rate_pct",0),
               "Alerts":o.get("total_alerts",0)} for mk,o in obs_data.items()]
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)


# =============================================================================
# TAB 7 — PROMPT EXPLORER
# FIX-2: imports from prompts_v2 (falls back to prompts if not found)
# =============================================================================

def tab_prompt_explorer(data):
    st.markdown('<div class="ph">🔍 Prompt Explorer</div>',unsafe_allow_html=True)
    if not data: st.info("No results yet."); return

    # FIX-2: use prompts_v2 to match run_evaluation.py; graceful fallback
    try:
        from prompts_v2 import get_prompt_titles, get_prompt_by_id
        st.caption("📋 Showing v2 prompts (no schema hints)")
    except ImportError:
        try:
            from prompts import get_prompt_titles, get_prompt_by_id
            st.caption("📋 Showing v1 prompts")
        except ImportError:
            st.error("prompts.py / prompts_v2.py not found."); return

    titles=get_prompt_titles()
    if not titles: st.error("No prompts found."); return
    sid=st.selectbox("Prompt",list(titles.keys()),format_func=lambda x:titles[x])
    if not sid: return
    pr=get_prompt_by_id(sid)
    if pr:
        c1,c2=st.columns(2)
        with c1: st.markdown(f"**Category:** `{pr.get('category','')}`")
        with c2: st.markdown(f"**Pillar:** `{pr.get('pillar','')}`")
        with st.expander("📋 Prompt Text"): st.write(pr.get("prompt",""))
        with st.expander("📄 Context / Schema"): st.write(pr.get("context","No context"))

    st.markdown("---")
    cols=st.columns(len(data))
    for i,(mk,_) in enumerate(data.items()):
        with cols[i]:
            color=MODEL_COLORS.get(mk,"#888")
            st.markdown(f'<div style="border-left:4px solid {color};padding-left:8px;margin-bottom:8px"><b>{MODEL_LABELS.get(mk,mk)}</b></div>',unsafe_allow_html=True)
            detail=load_detail(mk)
            raw=detail.get("responses",{}).get(sid,"_No response_")
            resp=safe_str(raw)
            scored=next((r for r in detail.get("scored_results",[]) if r.get("prompt_id")==sid),None)
            if scored:
                m1,m2,m3,m4=st.columns(4)
                m1.metric("Overall",f"{sf(scored.get('overall_pct',0)):.1f}%")
                m2.metric("DAX",f"{sf(scored.get('dax_scores',{}).get('pillar_score_pct')):.1f}%")
                mq=scored.get("mquery_scores",{}).get("pillar_score_pct")
                m3.metric("M-Query",f"{sf(mq):.1f}%" if mq is not None else "N/A")
                m4.metric("RAGAS",f"{sf(scored.get('ragas_scores',{}).get('pillar_score_pct')):.1f}%")
                dc=scored.get("dax_scores",{}).get("classification",{})
                mc_=scored.get("mquery_scores",{}).get("classification",{})
                vc=scored.get("visual_scores",{}).get("classification",{})
                if any(dc.values()): st.caption(f"DAX → P:{sf(dc.get('precision'))*100:.0f}% R:{sf(dc.get('recall'))*100:.0f}% F1:{sf(dc.get('f1_score'))*100:.0f}% Acc:{sf(dc.get('accuracy'))*100:.0f}%")
                if any(mc_.values()): st.caption(f"M-Q → P:{sf(mc_.get('precision'))*100:.0f}% R:{sf(mc_.get('recall'))*100:.0f}% F1:{sf(mc_.get('f1_score'))*100:.0f}% Acc:{sf(mc_.get('accuracy'))*100:.0f}%")
                if any(vc.values()): st.caption(f"Vis → P:{sf(vc.get('precision'))*100:.0f}% R:{sf(vc.get('recall'))*100:.0f}% F1:{sf(vc.get('f1_score'))*100:.0f}% Acc:{sf(vc.get('accuracy'))*100:.0f}%")
            lang="json" if sid in ("P08","P09") else "plaintext"
            st.code(resp,language=lang)


# =============================================================================
# TAB 8 — RUN EVALUATION
# =============================================================================

def tab_run(data):
    st.markdown('<div class="ph">▶️ Run Evaluation</div>',unsafe_allow_html=True)
    st.info(f"**Active Model:** {MODEL_LABELS.get(ACTIVE_MODEL,ACTIVE_MODEL)} — change `ACTIVE_MODEL` in config.py to switch")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("**Step 1 — Server health**")
        if st.button("🔍 Check Server Health",use_container_width=True):
            from model_runner import check_server_health
            with st.spinner("Checking..."): ok=check_server_health(ACTIVE_MODEL)
            if ok: st.success(f"✅ {MODEL_LABELS.get(ACTIVE_MODEL,ACTIVE_MODEL)} is ready")
            else:  st.error("❌ Server not reachable. Start it first.")
    with c2:
        st.markdown("**Step 2 — Run**")
        skip=st.checkbox("⚡ Skip RAGAS (faster)")
        if st.button("🚀 Run Evaluation Now",type="primary",use_container_width=True):
            from run_evaluation import run_evaluation
            with st.spinner(f"Running {MODEL_LABELS.get(ACTIVE_MODEL,ACTIVE_MODEL)}... 1-2 minutes"):
                run_evaluation(skip_ragas=skip)
            st.success("✅ Done! Dashboard refreshing.")
            st.cache_data.clear(); st.rerun()

    st.markdown("---"); st.markdown("**Terminal Commands**")
    st.code("python run_evaluation.py",language="bash")
    st.code("python run_evaluation.py --skip-ragas",language="bash")
    st.markdown("---"); st.markdown("**All Models Status**")
    for m in ["q2k","q6k","groq"]:
        lbl=MODEL_LABELS.get(m,m)
        if m in data or _GROQ_ALIASES.get(m) in data:
            real_key = m if m in data else _GROQ_ALIASES[m]
            pct=data[real_key].get("overall_pct",0); lat=data[real_key].get("avg_latency_ms",0)
            st.success(f"✅ {lbl} — {pct}% overall | {lat:.0f}ms avg")
        else:
            st.warning(f"⬜ {lbl} — not evaluated yet")
    with st.expander("Q2_K server"): st.code(LLAMA_SERVER_COMMANDS.get("q2k",""),language="bash")
    with st.expander("Q6_K server"): st.code(LLAMA_SERVER_COMMANDS.get("q6k",""),language="bash")


# =============================================================================
# MAIN
# =============================================================================

def main():
    st.markdown('<div class="main-header">📊 PowerBI Model Evaluation Dashboard</div>',unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Q2_K Baseline · Q6_K Post-FT · GPT OSS 120B (GROQ) — DAX · M-Query · Visual · RAGAS · Precision · Recall · F1 · Accuracy</div>',unsafe_allow_html=True)
    data=load_combined(); obs=load_obs()
    sidebar(data)
    t1,t2,t3,t4,t5,t6,t7,t8=st.tabs([
        "📊 Overview","🔷 DAX","🔗 M-Query","🎨 Visual",
        "🧠 RAGAS","📡 Observability","🔍 Prompt Explorer","▶️ Run Evaluation"])
    with t1: tab_overview(data)
    with t2: tab_dax(data)
    with t3: tab_mquery(data)
    with t4: tab_visual(data)
    with t5: tab_ragas(data)
    with t6: tab_observability(obs)
    with t7: tab_prompt_explorer(data)
    with t8: tab_run(data)

if __name__=="__main__":
    main()
