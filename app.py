#**Author's Note:** Portions of the data engineering pipeline, code optimization, and inline documentation within this notebook were developed with the assistance of Google's Gemini Large Language Model and Anthropic's Claude LLM

import os
import sys
import time as _time
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import gradio as gr
from transformers import T5TokenizerFast, AutoModelForSeq2SeqLM

# ==============================================================================
# 🗂️ DEPARTMENT MAPPER & GLOBAL CONFIGURATIONS
# ==============================================================================
CPU_STUDENT_PATH = "flan_t5_park_insights_v2"
CPU_BASE_PATH    = "google/flan-t5-base"
GLOBAL_CACHE     = {}  # Global dict to replace Streamlit's session state caching

BERTOPIC_NAME_MAP: dict[str, str] = {
    "0_campground_camping_tent_campers":       "Campground & Site Accommodation Quality",
    "1_bathrooms_showers_shower_bathroom":     "Sanitation & Hygiene Facility Upkeep",
    "2_desk_treated_spoke_speak":              "Front Desk Operations & Guest Relations",
    "9_helpful_customers_employees_unprofessional": "Staff Conduct & Customer Service",
    "3_pool_beach_lake_boat":                  "Recreational Water Assets & Aquatics Management",
    "4_trail_trails_hike_trees":               "Trail & Outdoor Recreation Infrastructure",
    "5_parks_ranger_rangers_national":         "Park Management & Ranger Operations",
    "6_vacation_tourist_trap_avoid":           "Value Perception & Tourist Experience Ratings",
    "7_golf_loud_music_cart":                  "Noise Mitigation: Vehicles & Amplified Sound",
    "8_boring_ridiculous_disappointment_sucks":"Overall Visitor Dissatisfaction & Negative Sentiment",
    "10_crowded_sleep_wedding_july":           "Capacity Management & Seasonal Crowding",
    "11_overpriced_fee_priced_dollars":        "Pricing Concerns & Fee Transparency",
    "12_cabin_cabins_sewer_electric":          "Cabin Utility Infrastructure & Maintenance",
    "13_dog_dogs_animals_leash":               "Pet Policy & Animal Management",
    "14_refund_card_deposit_credit":           "Refund Processing & Deposit Disputes",
    "15_information_fix_advertising_false":    "Misleading Advertising & Information Accuracy",
    "16_grass_dump_picnic_table":              "Grounds Maintenance & Common Area Upkeep",
    "17_rv_trailer_trailers_rvs":              "RV & Large Vehicle Site Accommodation",
    "18_tour_cave_amenities_hotel":            "Lodging Amenities & Attraction Quality",
    "19_covid_mask_masks_safe":                "Health & Safety Policy Compliance",
    "20_reservation_reservations_rent_reserved":"Reservation System & Booking Experience",
    "21_gate_privacy_spaces_locked":           "Site Privacy, Access Control & Security",
    "22_noise_loud_train_highway":             "Noise Mitigation: Traffic & Environmental Sound",
    "23_returning_recommended_advice_needless":"Return Visit Intent & Recommendation Signals",
    "24_restaurant_lodge_eat_breakfast":       "On-Site Dining & Food Service Quality",
    "25_stars_star_review_zero":               "Review Ratings & Credibility Signals",
    "26_translated_la_que_en":                 "Multilingual & Translated Guest Feedback",
    "27_wifi_cable_internet_tv":               "Digital Connectivity & Entertainment Utilities",
    "28_koas_standards_corporate_campgrounds": "Brand Standards & Corporate Consistency",
    "29_joke_disappointing_kidding_hated":     "Severe Dissatisfaction & Strongly Negative Feedback",
}

BERTOPIC_ID_MAP: dict[str, str] = {str(i): label for i, label in enumerate(BERTOPIC_NAME_MAP.values())}
DEPT_TOPIC_MAP: dict[str, str] = {**BERTOPIC_NAME_MAP, **BERTOPIC_ID_MAP}

# ==============================================================================
# 📦 DATA & MODEL LOADER FUNCTIONS
# ==============================================================================
def load_data() -> pd.DataFrame:
    path = "operational_df_checkpoint.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file missing: {path}")
    df = pd.read_parquet(path)
    
    if 'Region' not in df.columns:
        region_map = {
            'Midwest':   ['Illinois','Indiana','Iowa','Kansas','Michigan','Minnesota','Missouri','Nebraska','North Dakota','Ohio','South Dakota','Wisconsin'],
            'Northeast': ['Connecticut','Maine','Massachusetts','New Hampshire','New Jersey','New York','Pennsylvania','Rhode Island','Vermont'],
            'South':     ['Alabama','Arkansas','Delaware','Florida','Georgia','Kentucky','Louisiana','Maryland','Mississippi','North Carolina','Oklahoma','South Carolina','Tennessee','Texas','Virginia','West Virginia'],
            'West':      ['Alaska','Arizona','California','Colorado','Hawaii','Idaho','Montana','Nevada','New Mexico','Oregon','Utah','Washington','Wyoming'],
        }
        state_to_region = {s: r for r, states in region_map.items() for s in states}
        df['Region'] = df['state'].map(state_to_region).fillna('Other')

    if 'YearQuarter' not in df.columns:
        time_col = 'unix_time' if 'unix_time' in df.columns else 'time'
        if time_col in df.columns:
            dt = pd.to_datetime(df[time_col], unit='ms', errors='coerce')
            if dt.dt.year.mean() > 2030 or dt.dt.year.mean() < 1990:
                dt = pd.to_datetime(df[time_col], unit='s', errors='coerce')
            df['YearQuarter'] = dt.dt.to_period('Q').astype(str)

    df['Department'] = df['Topic'].astype(str).map(DEPT_TOPIC_MAP).fillna("General Operations")
    return df

def load_student_model():
    tok = T5TokenizerFast.from_pretrained(CPU_STUDENT_PATH)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(CPU_STUDENT_PATH, low_cpu_mem_usage=True).eval()
    return tok, mdl

def load_base_model():
    tok = T5TokenizerFast.from_pretrained(CPU_BASE_PATH)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(CPU_BASE_PATH, low_cpu_mem_usage=True).eval()
    return tok, mdl

# Bootstrap Data
df = load_data()

# ==============================================================================
# 🧠 NLP GENERATION INFERENCE LOGIC
# ==============================================================================
SYSTEM_INSTRUCTION = (
    "You are a senior corporate business intelligence analyst. "
    "Synthesize the raw customer complaints below into ONE single, highly professional executive observation sentence.\n"
    "Rules:\n"
    "- If TARGET TYPE is STATE  → begin: 'Visitors in this state frequently report that…'\n"
    "- If TARGET TYPE is REGION → begin: 'Across this multi-state region, stakeholders consistently observe that…'\n"
    "- If TARGET TYPE is PARK   → begin: 'Customers evaluate this specific park as a lower-value asset, noting that…'\n"
    "Output exactly ONE polished sentence. No preamble. No bullet points."
)

OPENER_MAP = {
    "state":  "Begin exactly with: 'Visitors in this state frequently report that...'",
    "region": "Begin exactly with: 'Across this multi-state region, stakeholders consistently observe that...'",
    "park":   "Begin exactly with: 'Customers evaluate this specific park as a lower-value asset, noting that...'",
}

def _run_inference(prompt: str, tokenizer, model) -> dict:
    inputs = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=512)
    input_tokens = inputs["input_ids"].shape[1]
    t0 = _time.perf_counter()
    with torch.inference_mode():
        gen_ids = model.generate(
            **inputs, max_new_tokens=110, num_beams=4, repetition_penalty=1.3, no_repeat_ngram_size=3, early_stopping=True
        )
    latency_ms = (_time.perf_counter() - t0) * 1000
    output_tokens = gen_ids.shape[1] - input_tokens
    text = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    return {"text": text, "latency_ms": latency_ms, "input_tokens": input_tokens, "output_tokens": output_tokens}

def run_inference_wrapper(scope_title, scope_level, category_name, text_sample, model_label):
    clean = pd.Series(list(text_sample)).dropna().drop_duplicates()
    sample = clean.sample(n=min(10, len(clean)), random_state=42).astype(str).tolist()
    bullets = "\n".join(f"• {r}" for r in sample)
    prompt = f"{SYSTEM_INSTRUCTION}\n\n{OPENER_MAP.get(scope_level, '')}\n[TARGET TYPE: {scope_level.upper()}]\nRaw Complaint Dataset for {scope_title} ({category_name}):\n{bullets}\n\nExecutive summary sentence:"
    
    tok, mdl = load_student_model() if model_label == "student" else load_base_model()
    return _run_inference(prompt, tok, mdl)

# ==============================================================================
# 🗺️ CASCADING MENU DROPDOWN LOGIC
# ==============================================================================
def update_state_dropdown(region):
    subset = df[df['Region'] == region]
    states = ["— ALL STATES —"] + sorted(subset['state'].dropna().unique().tolist())
    return gr.Dropdown(choices=states, value="— ALL STATES —"), gr.Dropdown(choices=["— ALL PARKS —"], value="— ALL PARKS —")

def update_park_dropdown(region, state):
    subset = df[df['Region'] == region]
    if state != "— ALL STATES —":
        subset = subset[subset['state'] == state]
    parks = ["— ALL PARKS —"] + sorted(subset['park_name'].dropna().unique().tolist())
    return gr.Dropdown(choices=parks, value="— ALL PARKS —")

# ==============================================================================
# 📊 MASTER DASHBOARD RENDERER
# ==============================================================================
def render_dashboard(region, state, park, show_ai, show_compare, show_bar, show_matrix, show_heatmap, show_line, show_samples):
    subset = df[df['Region'] == region].copy()
    scope_title, scope_level = region, "region"
    
    if state != "— ALL STATES —":
        subset = subset[subset['state'] == state]
        scope_title, scope_level = state, "state"
    if park != "— ALL PARKS —":
        subset = subset[subset['park_name'] == park]
        scope_title, scope_level = park, "park"
        
    if subset.empty:
        return "<h3 style='color:red;'>⚠️ No data available for selected criteria.</h3>", "", "", gr.Plot(visible=False), gr.Dataframe(visible=False), gr.Plot(visible=False), gr.Plot(visible=False), gr.Dataframe(visible=False)

    # 1. Metrics Panel HTML
    metrics_html = f"""
    <div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; text-align: center; margin-bottom: 1rem;'>
        <div style='background: #1a1a2e; padding: 1rem; border-radius: 8px; border: 1px solid #333;'><span style='color: #888; font-size: 0.8rem; text-transform: uppercase;'>Scope</span><div style='font-size: 1.4rem; font-weight: bold; color: #00d4ff;'>{scope_title.upper()[:30]}</div></div>
        <div style='background: #1a1a2e; padding: 1rem; border-radius: 8px; border: 1px solid #333;'><span style='color: #888; font-size: 0.8rem; text-transform: uppercase;'>Depth</span><div style='font-size: 1.4rem; font-weight: bold; color: #e94560;'>{scope_level.upper()}</div></div>
        <div style='background: #1a1a2e; padding: 1rem; border-radius: 8px; border: 1px solid #333;'><span style='color: #888; font-size: 0.8rem; text-transform: uppercase;'>Records</span><div style='font-size: 1.4rem; font-weight: bold; color: #fff;'>{len(subset):,}</div></div>
    </div>
    """

    dept_counts = subset['Department'].value_counts()
    top_dept = dept_counts.index[0] if not dept_counts.empty else "General Operations"
    text_col = 'sentence' if 'sentence' in df.columns else 'text'
    _text_pool = subset[subset['Department'] == top_dept][text_col]
    if _text_pool.empty: _text_pool = subset[text_col]
    _clean_pool = _text_pool.dropna().drop_duplicates()
    _sample_tuple = tuple(_clean_pool.sample(n=min(10, len(_clean_pool)), random_state=42).astype(str).tolist())

    # 2. AI Executive Summary
    ai_html = ""
    if show_ai:
        key = f"summary_{scope_title}_{top_dept}_student"
        if key not in GLOBAL_CACHE:
            GLOBAL_CACHE[key] = run_inference_wrapper(scope_title, scope_level, top_dept, _sample_tuple, "student")
        res = GLOBAL_CACHE[key]
        rate = res['output_tokens'] / (res['latency_ms'] / 1000) if res['latency_ms'] > 0 else 0
        ai_html = f'<div class="summary-card"><span class="summary-label">▐ Executive Intelligence Report</span><div class="dept-banner">PRIMARY ISSUE DOMAIN → {top_dept.upper()}</div>{res["text"]}<span class="summary-scope">Scope: {scope_title} &nbsp;|&nbsp; Depth: {scope_level.upper()} &nbsp;|&nbsp; n={len(_text_pool):,} sentences analysed</span><br><span class="model-badge">ENGINE: FLAN-T5 STUDENT · {res["latency_ms"]:.0f} ms · {res["input_tokens"]} in / {res["output_tokens"]} out · {rate:.1f} tok/s</span></div>'

    # 3. Model Comparison Panel
    compare_html = ""
    if show_compare:
        s_key, b_key = f"summary_{scope_title}_{top_dept}_student", f"summary_{scope_title}_{top_dept}_base"
        if s_key not in GLOBAL_CACHE: GLOBAL_CACHE[s_key] = run_inference_wrapper(scope_title, scope_level, top_dept, _sample_tuple, "student")
        if b_key not in GLOBAL_CACHE: GLOBAL_CACHE[b_key] = run_inference_wrapper(scope_title, scope_level, top_dept, _sample_tuple, "base")
        stu, base = GLOBAL_CACHE[s_key], GLOBAL_CACHE[b_key]
        s_rate = stu['output_tokens'] / (stu['latency_ms'] / 1000) if stu['latency_ms'] > 0 else 0
        b_rate = base['output_tokens'] / (base['latency_ms'] / 1000) if base['latency_ms'] > 0 else 0
        delta = base['latency_ms'] - stu['latency_ms']
        d_str = f"+{delta:.0f} ms slower" if delta > 0 else f"{abs(delta):.0f} ms faster"
        compare_html = f'<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem;"><div><p style="color:#00d4ff;">🎓 Fine-Tuned Student</p><div class="summary-card" style="border-left-color:#00d4ff;"><span class="summary-label">▐ {CPU_STUDENT_PATH}</span>{stu["text"]}<br><span class="model-badge">{stu["latency_ms"]:.0f} ms · {stu["input_tokens"]} in / {stu["output_tokens"]} out</span></div></div><div><p style="color:#9d8cff;">📦 Base Model (google/flan-t5-base)</p><div class="summary-card" style="border-left-color:#9d8cff;"><span class="summary-label">▐ google/flan-t5-base</span>{base["text"]}<br><span class="model-badge">{base["latency_ms"]:.0f} ms ({d_str}) · {base["input_tokens"]} in / {base["output_tokens"]} out</span></div></div></div>'

    # Charts & Tables Processing
    fig_bar = gr.Plot(visible=False)
    if show_bar and not dept_counts.empty:
        ch_df = dept_counts.reset_index()
        ch_df.columns = ['Operational Category', 'Count']
        f = px.bar(ch_df, x='Count', y='Operational Category', orientation='h', color='Count', color_continuous_scale='Blues', template='plotly_dark')
        f.update_layout(yaxis={'categoryorder': 'total ascending'}, margin=dict(l=0, r=10, t=10, b=0), coloraxis_showscale=False)
        fig_bar = gr.Plot(value=f, visible=True)

    risk_out = pd.DataFrame()
    if show_matrix and not dept_counts.empty:
        m_df = dept_counts.reset_index()
        m_df.columns = ['Category', 'Mentions']
        m_df['Prevalence %'] = ((m_df['Mentions'] / m_df['Mentions'].sum()) * 100).round(1)
        m_df['Risk Level'] = pd.cut(m_df['Prevalence %'], bins=[-1, 3.0, 8.0, 100.0], labels=['🟢 Low', '🟡 Medium', '🔴 High'])
        risk_out = m_df[['Category', 'Mentions', 'Prevalence %', 'Risk Level']].head(8)

    fig_heatmap = gr.Plot(visible=False)
    if show_heatmap and 'YearQuarter' in subset.columns and len(subset['YearQuarter'].dropna().unique()) > 1:
        hm_df = subset[subset['Department'].isin(dept_counts.head(10).index.tolist())].groupby(['YearQuarter', 'Department']).size().reset_index(name='Volume')
        piv = hm_df.pivot(index='Department', columns='YearQuarter', values='Volume').fillna(0)
        f_hm = px.imshow(piv[sorted(piv.columns)], color_continuous_scale='Blues', aspect='auto', template='plotly_dark')
        f_hm.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickangle=-35, coloraxis_colorbar=dict(thickness=12))
        fig_heatmap = gr.Plot(value=f_hm, visible=True)

    fig_velocity = gr.Plot(visible=False)
    if show_line and 'YearQuarter' in subset.columns and len(subset['YearQuarter'].dropna().unique()) > 1:
        t_df = subset.groupby(['YearQuarter', 'Department']).size().reset_index(name='Volume')
        t_df = t_df[t_df['Department'].isin(dept_counts.head(4).index.tolist())].sort_values('YearQuarter')
        f_line = px.line(t_df, x='YearQuarter', y='Volume', color='Department', markers=True, template='plotly_dark')
        f_line.update_layout(legend=dict(orientation='h', y=1.02, x=1), margin=dict(l=0, r=0, t=30, b=0))
        fig_velocity = gr.Plot(value=f_line, visible=True)

    samples_out = pd.DataFrame()
    if show_samples:
        s_df = subset[subset['Department'] == top_dept][text_col].dropna().drop_duplicates()
        if not s_df.empty:
            samples_out = s_df.sample(n=min(15, len(s_df)), random_state=7).reset_index(drop=True).to_frame(name="Review Text")
            samples_out.index += 1
            samples_out = samples_out.reset_index().rename(columns={'index': '#'})

    return metrics_html, ai_html, compare_html, fig_bar, gr.Dataframe(value=risk_out, visible=show_matrix), fig_heatmap, fig_velocity, gr.Dataframe(value=samples_out, visible=show_samples)

# ==============================================================================
# 🏢 GRADIO BLOCKS INTERFACE
# ==============================================================================
custom_css = """
.summary-card { background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); border-left: 5px solid #00d4ff; border-radius: 8px; padding: 1.4rem 1.6rem; margin: 0.5rem 0 1.2rem 0; color: #e8f4f8; font-family: 'Georgia', serif; font-size: 1.05rem; line-height: 1.7; box-shadow: 0 4px 15px rgba(0,212,255,0.15); }
.summary-label { font-family: 'Courier New', monospace; font-size: 0.72rem; letter-spacing: 0.18em; color: #00d4ff; text-transform: uppercase; margin-bottom: 0.5rem; display: block; }
.summary-scope { font-family: 'Courier New', monospace; font-size: 0.8rem; color: #7ecfea; margin-top: 0.75rem; display: block; }
.model-badge { display: inline-block; background: rgba(0,212,255,0.12); border: 1px solid rgba(0,212,255,0.35); border-radius: 4px; padding: 2px 8px; font-size: 0.68rem; letter-spacing: 0.1em; color: #00d4ff; font-family: 'Courier New', monospace; margin-top: 0.6rem; }
.dept-banner { background: #1a1a2e; border-radius: 6px; padding: 0.6rem 1rem; font-family: 'Courier New', monospace; font-size: 0.78rem; color: #e94560; letter-spacing: 0.06em; margin-bottom: 0.4rem; }
"""

valid_regions = sorted(df['Region'].dropna().unique().tolist())
default_region = "South" if "South" in valid_regions else valid_regions[0]

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    with gr.Sidebar():
        gr.Markdown("# 🌲 Park Ops Intelligence\n*Powered by BERTopic + Flan-T5 Student*")
        gr.Markdown("---")
        gr.Markdown("### 🗺️ Geographic Drill-Down")
        region_drop = gr.Dropdown(choices=valid_regions, value=default_region, label="① Region")
        state_drop = gr.Dropdown(choices=["— ALL STATES —"], value="— ALL STATES —", label="② State")
        park_drop = gr.Dropdown(choices=["— ALL PARKS —"], value="— ALL PARKS —", label="③ Park")
        
        gr.Markdown("---")
        gr.Markdown("### 📦 Report Modules")
        show_ai = gr.Checkbox(value=True, label="🧠 AI Executive Summary")
        show_compare = gr.Checkbox(value=False, label="⚖️ Model Comparison Panel")
        show_bar = gr.Checkbox(value=True, label="📈 Frequency Distribution")
        show_matrix = gr.Checkbox(value=True, label="🧮 Risk Matrix")
        show_heatmap = gr.Checkbox(value=True, label="🌡️ Topic × Time Heatmap")
        show_line = gr.Checkbox(value=True, label="📉 Historical Trend Velocity")
        show_samples = gr.Checkbox(value=False, label="📋 Raw Review Samples")
        
        gr.Markdown("---")
        run_btn = gr.Button("🚀 Generate Intelligence Report", variant="primary")

    # Layout Workspace
    metrics_disp = gr.HTML()
    ai_summary_disp = gr.HTML()
    comparison_disp = gr.HTML()
    
    with gr.Row():
        bar_plot = gr.Plot()
        matrix_dataframe = gr.Dataframe()
        
    heatmap_plot = gr.Plot()
    velocity_plot = gr.Plot()
    samples_dataframe = gr.Dataframe()

    # Link cascading events
    region_drop.change(fn=update_state_dropdown, inputs=region_drop, outputs=[state_drop, park_drop])
    state_drop.change(fn=update_park_dropdown, inputs=[region_drop, state_drop], outputs=park_drop)
    
    # Event wiring map
    inputs_list = [region_drop, state_drop, park_drop, show_ai, show_compare, show_bar, show_matrix, show_heatmap, show_line, show_samples]
    outputs_list = [metrics_disp, ai_summary_disp, comparison_disp, bar_plot, matrix_dataframe, heatmap_plot, velocity_plot, samples_dataframe]
    
    run_btn.click(fn=render_dashboard, inputs=inputs_list, outputs=outputs_list)
    demo.load(fn=render_dashboard, inputs=inputs_list, outputs=outputs_list)

if __name__ == "__main__":
    demo.launch()