"""
╔══════════════════════════════════════════════════════════════════╗
║     CROP YIELD PREDICTION — Live Interactive Dashboard           ║
║     Run: python app.py  →  open http://127.0.0.1:8050           ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# ML imports
# ─────────────────────────────────────────────────────────────────
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────────────────────────
# 1.  LOAD & CLEAN
# ─────────────────────────────────────────────────────────────────
print("⏳  Loading & cleaning data …")

df = pd.read_csv("crop_production.csv")
df.columns      = df.columns.str.strip()
df["Season"]    = df["Season"].str.strip()
df["Crop"]      = df["Crop"].str.strip()
df["State_Name"]= df["State_Name"].str.strip()
df["District_Name"] = df["District_Name"].str.strip()

df.dropna(subset=["Production", "Area"], inplace=True)
df = df[(df["Area"] > 0) & (df["Production"] >= 0)]
df["Yield"] = df["Production"] / df["Area"]

q_low, q_high = df["Yield"].quantile(0.01), df["Yield"].quantile(0.99)
df = df[(df["Yield"] >= q_low) & (df["Yield"] <= q_high)]

# ─────────────────────────────────────────────────────────────────
# 2.  TRAIN MODELS  (once at startup)
# ─────────────────────────────────────────────────────────────────
print("🌲  Training models …")

le_state  = LabelEncoder()
le_season = LabelEncoder()
le_crop   = LabelEncoder()

df["State_enc"]  = le_state.fit_transform(df["State_Name"])
df["Season_enc"] = le_season.fit_transform(df["Season"])
df["Crop_enc"]   = le_crop.fit_transform(df["Crop"])

FEATURES = ["State_enc", "Season_enc", "Crop_enc", "Crop_Year", "Area"]
X, y = df[FEATURES], df["Yield"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression":  LinearRegression(),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=100, random_state=42),
}
results = {}
for name, mdl in models.items():
    mdl.fit(X_train, y_train)
    preds = np.clip(mdl.predict(X_test), 0, None)
    results[name] = {
        "model": mdl,
        "preds": preds,
        "R2":    round(r2_score(y_test, preds), 4),
        "MAE":   round(mean_absolute_error(y_test, preds), 3),
        "RMSE":  round(np.sqrt(mean_squared_error(y_test, preds)), 3),
    }

best_model = results["Random Forest"]["model"]
feat_imp   = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
feat_labels = {"State_enc": "State", "Season_enc": "Season", "Crop_enc": "Crop Type",
               "Crop_Year": "Year", "Area": "Area"}
feat_imp.index = [feat_labels.get(i, i) for i in feat_imp.index]

y_test_vals  = y_test.values
rf_preds     = results["Random Forest"]["preds"]
print("✅  Models trained.")

# ─────────────────────────────────────────────────────────────────
# 3.  COLOUR PALETTE & THEME
# ─────────────────────────────────────────────────────────────────
BG      = "#0a0f1e"
SURFACE = "#111827"
CARD    = "#1a2235"
BORDER  = "#243050"
GREEN   = "#00e5a0"
BLUE    = "#4da6ff"
PURPLE  = "#c084fc"
YELLOW  = "#fbbf24"
RED     = "#f87171"
MUTED   = "#64748b"
TEXT    = "#e2e8f0"

PALETTE = [GREEN, BLUE, PURPLE, YELLOW, RED, "#fb923c", "#34d399", "#818cf8"]

plotly_layout = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color=TEXT, size=12),
    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.06)", zeroline=False,
               linecolor=BORDER, tickfont=dict(size=10)),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.06)", zeroline=False,
               linecolor=BORDER, tickfont=dict(size=10)),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    hoverlabel=dict(bgcolor=CARD, font_color=TEXT, bordercolor=BORDER),
)

# ─────────────────────────────────────────────────────────────────
# 4.  CHART BUILDERS
# ─────────────────────────────────────────────────────────────────

def make_trend_chart():
    yt = df.groupby("Crop_Year")["Yield"].mean().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=yt["Crop_Year"], y=yt["Yield"].round(2),
        mode="lines+markers",
        line=dict(color=GREEN, width=2.5),
        marker=dict(size=6, color=GREEN),
        fill="tozeroy",
        fillcolor="rgba(0,229,160,.08)",
        name="Avg Yield",
        hovertemplate="Year: %{x}<br>Avg Yield: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout,
        title=dict(text="📈 Avg Yield Trend (1997–2015)", font=dict(size=13, color=TEXT)),
        xaxis_title="Year", yaxis_title="Yield (t/ha)")
    return fig


def make_season_bar():
    sy = df.groupby("Season")["Yield"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(sy, x="Season", y="Yield", color="Season",
                 color_discrete_sequence=PALETTE,
                 text=sy["Yield"].round(2))
    fig.update_traces(textposition="outside", textfont_size=11, marker_line_width=0)
    fig.update_layout(**plotly_layout,
        title=dict(text="🌿 Avg Yield by Season", font=dict(size=13, color=TEXT)),
        showlegend=False, yaxis_title="Avg Yield (t/ha)")
    return fig


def make_top_crops_chart():
    tc = df.groupby("Crop")["Yield"].mean().sort_values(ascending=False).head(15).reset_index()
    fig = px.bar(tc, x="Yield", y="Crop", orientation="h",
                 color="Yield", color_continuous_scale=["#1e3a5f", GREEN])
    fig.update_layout(**plotly_layout,
        title=dict(text="🥇 Top 15 Crops by Avg Yield", font=dict(size=13, color=TEXT)),
        coloraxis_showscale=False, xaxis_title="Avg Yield (t/ha)", yaxis_title="",
        yaxis=dict(tickfont=dict(size=10), **{k:v for k,v in plotly_layout["yaxis"].items() if k not in ["tickfont"]}))
    return fig


def make_season_donut():
    sp = df.groupby("Season")["Production"].sum().reset_index()
    fig = go.Figure(go.Pie(
        labels=sp["Season"], values=sp["Production"],
        hole=0.6, marker_colors=PALETTE,
        textinfo="percent+label",
        hovertemplate="%{label}<br>%{value:.2e} tonnes<extra></extra>",
    ))
    fig.update_layout(**plotly_layout,
        title=dict(text="🌾 Production Share by Season", font=dict(size=13, color=TEXT)))
    return fig


def make_state_chart():
    sv = df.groupby("State_Name")["Yield"].mean().sort_values(ascending=False).head(12).reset_index()
    fig = px.bar(sv, x="State_Name", y="Yield", color="Yield",
                 color_continuous_scale=["#1e3a8a", BLUE])
    fig.update_layout(**plotly_layout,
        title=dict(text="🗺️ Top 12 States by Avg Yield", font=dict(size=13, color=TEXT)),
        coloraxis_showscale=False, xaxis_title="", yaxis_title="Avg Yield (t/ha)",
        xaxis=dict(tickangle=-30, tickfont=dict(size=9), **{k:v for k,v in plotly_layout["xaxis"].items() if k not in ["tickangle","tickfont"]}))
    return fig


def make_area_chart():
    ac = df.groupby("Crop")["Area"].sum().sort_values(ascending=False).head(10).reset_index()
    ac["Area_M"] = (ac["Area"] / 1e6).round(1)
    fig = px.bar(ac, x="Area_M", y="Crop", orientation="h", color="Area_M",
                 color_continuous_scale=["#2d1b69", PURPLE])
    fig.update_layout(**plotly_layout,
        title=dict(text="🌱 Area Harvested — Top 10 Crops (M ha)", font=dict(size=13, color=TEXT)),
        coloraxis_showscale=False, xaxis_title="Million Hectares", yaxis_title="",
        yaxis=dict(tickfont=dict(size=10), **{k:v for k,v in plotly_layout["yaxis"].items() if k not in ["tickfont"]}))
    return fig

def make_model_compare():
    names = list(results.keys())
    r2s = [results[n]["R2"] for n in names]
    colors = [RED, GREEN, YELLOW]

    fig = go.Figure(go.Bar(
        x=names,
        y=r2s,
        marker_color=colors,
        marker_line_width=0,
        text=[f"{v*100:.1f}%" for v in r2s],
        textposition="outside",
        textfont=dict(size=13, color=TEXT),
        hovertemplate="%{x}<br>R²: %{y:.4f}<extra></extra>",
    ))

    layout = plotly_layout.copy()
    layout["yaxis"] = {
        **layout.get("yaxis", {}),
        "range": [0, 1.12],
        "tickformat": ".0%",
    }

    fig.update_layout(
        **layout,
        title=dict(
            text="🏆 Model R² Comparison",
            font=dict(size=13, color=TEXT)
        ),
        showlegend=False
    )

    return fig


def make_pred_actual():
    n = min(300, len(y_test_vals))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_test_vals[:n], y=rf_preds[:n],
        mode="markers",
        marker=dict(color=GREEN, size=5, opacity=0.6),
        name="Predictions",
        hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
    ))
    mx = float(max(y_test_vals[:n].max(), rf_preds[:n].max()))
    fig.add_trace(go.Scatter(
        x=[0, mx], y=[0, mx],
        mode="lines", line=dict(color=BLUE, dash="dash", width=1.5),
        name="Perfect Fit",
    ))
    fig.update_layout(**plotly_layout,
        title=dict(text="🎯 Random Forest: Predicted vs Actual", font=dict(size=13, color=TEXT)),
        xaxis_title="Actual Yield", yaxis_title="Predicted Yield")
    return fig



def make_feat_imp():
    fig = go.Figure(go.Bar(
        x=feat_imp.values,
        y=feat_imp.index,
        orientation="h",
        marker=dict(
            color=feat_imp.values,
            colorscale=[[0, "#1e3a5f"], [1, GREEN]],
            line_width=0
        ),
        text=[f"{v*100:.1f}%" for v in feat_imp.values],
        textposition="outside",
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))

    layout = plotly_layout.copy()
    layout["yaxis"] = {
        **layout.get("yaxis", {}),
        "tickfont": dict(size=12)
    }

    fig.update_layout(
        **layout,
        title=dict(
            text="🔍 Feature Importance (Random Forest)",
            font=dict(size=13, color=TEXT)
        ),
        xaxis_title="Importance Score",
        yaxis_title=""
    )

    return fig


def make_corr_heatmap():
    corr = df[["Area", "Production", "Yield", "Crop_Year"]].corr().round(3)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale=[[0, "#1e3a8a"], [0.5, SURFACE], [1, GREEN]],
        zmin=-1, zmax=1,
        text=corr.values.round(2), texttemplate="%{text}",
        hovertemplate="%{x} vs %{y}: %{z}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout,
        title=dict(text="🔗 Correlation Heatmap", font=dict(size=13, color=TEXT)))
    return fig


def make_yield_dist():
    fig = go.Figure(go.Histogram(
        x=df["Yield"], nbinsx=80,
        marker_color=BLUE, opacity=0.8,
        hovertemplate="Yield: %{x:.2f}<br>Count: %{y}<extra></extra>",
    ))
    fig.update_layout(**plotly_layout,
        title=dict(text="📊 Yield Distribution", font=dict(size=13, color=TEXT)),
        xaxis_title="Yield (t/ha)", yaxis_title="Frequency",
        bargap=0.05)
    return fig


# ─────────────────────────────────────────────────────────────────
# 5.  HELPERS — KPI cards & CSS
# ─────────────────────────────────────────────────────────────────

def kpi(label, value, sub, color):
    return html.Div([
        html.P(label, style={"fontSize": "0.7rem", "color": MUTED, "textTransform": "uppercase",
                              "letterSpacing": "0.8px", "marginBottom": "6px"}),
        html.P(value, style={"fontSize": "1.6rem", "fontWeight": "700", "color": color,
                              "fontFamily": "DM Mono, monospace", "lineHeight": "1"}),
        html.P(sub,   style={"fontSize": "0.68rem", "color": MUTED, "marginTop": "4px"}),
    ], style={
        "background": CARD, "border": f"1px solid {BORDER}", "borderRadius": "12px",
        "padding": "16px 18px", "flex": "1", "minWidth": "130px",
    })


STYLES = f"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;600&display=swap');
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ background: {BG}; font-family: 'DM Sans', sans-serif; color: {TEXT}; }}
.card {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 4px;
    transition: box-shadow .25s;
}}
.card:hover {{ box-shadow: 0 8px 32px rgba(0,229,160,.1); }}
::-webkit-scrollbar {{ width: 6px; }} ::-webkit-scrollbar-track {{ background: {BG}; }}
::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 3px; }}
.Select-control, .Select-menu-outer {{ background: {CARD} !important; color: {TEXT} !important; border-color: {BORDER} !important; }}
"""

# ─────────────────────────────────────────────────────────────────
# 6.  BUILD LAYOUT
# ─────────────────────────────────────────────────────────────────

app = dash.Dash(__name__, title="Crop Yield Dashboard")
app.index_string = f"""<!DOCTYPE html>
<html>
  <head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>{STYLES}</style>
  </head>
  <body>{{%app_entry%}}{{%config%}}{{%scripts%}}{{%renderer%}}</body>
</html>"""

# ── Dropdown options ──
states_opts  = [{"label": s, "value": s} for s in sorted(df["State_Name"].unique())]
seasons_opts = [{"label": s, "value": s} for s in sorted(df["Season"].unique())]
crops_opts   = [{"label": c, "value": c} for c in sorted(df["Crop"].unique())]

DD_STYLE = {
    "background": CARD, "color": TEXT, "border": f"1px solid {BORDER}",
    "borderRadius": "8px", "fontSize": "0.85rem",
}

app.layout = html.Div(style={"background": BG, "minHeight": "100vh", "padding": "0 0 40px"}, children=[

    # ── HEADER ───────────────────────────────────────────────────
    html.Div(style={
        "background": f"linear-gradient(135deg, #061a10 0%, {BG} 70%)",
        "borderBottom": f"1px solid {BORDER}", "padding": "18px 40px",
        "display": "flex", "alignItems": "center", "justifyContent": "space-between",
        "position": "sticky", "top": "0", "zIndex": "999",
    }, children=[
        html.Div(style={"display":"flex","alignItems":"center","gap":"14px"}, children=[
            html.Div("🌾", style={
                "width":"42px","height":"42px","borderRadius":"10px",
                "background":f"linear-gradient(135deg,{GREEN},{BLUE})",
                "display":"flex","alignItems":"center","justifyContent":"center","fontSize":"20px",
            }),
            html.Div([
                html.H1("Crop Yield Prediction", style={"fontSize":"1.15rem","fontWeight":"700","letterSpacing":"-.3px"}),
                html.P("India Agriculture Dataset · 1997–2015", style={"fontSize":".7rem","color":MUTED,"letterSpacing":".5px"}),
            ]),
        ]),
        html.Div("🟢  Dashboard Live", style={
            "background": "rgba(0,229,160,.12)", "border": f"1px solid {GREEN}",
            "color": GREEN, "padding": "5px 14px", "borderRadius": "20px",
            "fontSize": ".75rem", "fontFamily": "DM Mono, monospace",
        }),
    ]),

    html.Div(style={"padding": "28px 40px"}, children=[

        # ── KPI CARDS ────────────────────────────────────────────
        html.Div(style={"display":"flex","gap":"12px","flexWrap":"wrap","marginBottom":"28px"}, children=[
            kpi("Raw Rows",     "246K",   "Total records",     BLUE),
            kpi("Clean Rows",   "239K",   "After cleaning",    GREEN),
            kpi("Removed",      "6,154",  "Nulls / invalid",   RED),
            kpi("States",       "33",     "Indian states",     YELLOW),
            kpi("Crops",        "124",    "Unique crops",      PURPLE),
            kpi("Seasons",      "6",      "Kharif, Rabi…",     "#fb923c"),
            kpi("Best R²",      "92.65%", "Random Forest",     GREEN),
        ]),

        # ── FILTERS ──────────────────────────────────────────────
        html.Div(style={
            "background": CARD, "border": f"1px solid {BORDER}", "borderRadius": "14px",
            "padding": "16px 20px", "marginBottom": "24px",
            "display": "flex", "gap": "16px", "flexWrap": "wrap", "alignItems": "center",
        }, children=[
            html.Span("🔎  Filters:", style={"color": MUTED, "fontSize": ".82rem", "fontWeight": "600"}),
            dcc.Dropdown(id="state-filter",  options=states_opts,
                         placeholder="All States",  multi=True,
                         style={"minWidth":"220px","flex":"1"}, className="dash-dd"),
            dcc.Dropdown(id="season-filter", options=seasons_opts,
                         placeholder="All Seasons", multi=True,
                         style={"minWidth":"200px","flex":"1"}, className="dash-dd"),
            dcc.Dropdown(id="crop-filter",   options=crops_opts,
                         placeholder="All Crops",   multi=True,
                         style={"minWidth":"220px","flex":"1"}, className="dash-dd"),
            dcc.RangeSlider(id="year-slider",
                min=1997, max=2015, step=1, value=[1997, 2015],
                marks={y: {"label": str(y), "style": {"color": MUTED, "fontSize": "10px"}}
                       for y in range(1997, 2016, 3)},
                tooltip={"placement": "bottom", "always_visible": True},
                className="year-slider",
            ),
        ]),

        # ── ROW 1: trend + season bar ─────────────────────────────
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"20px","marginBottom":"20px"}, children=[
            html.Div(dcc.Graph(id="trend-chart", config={"displayModeBar": False}), className="card"),
            html.Div(dcc.Graph(id="season-bar",  config={"displayModeBar": False}), className="card"),
        ]),

        # ── ROW 2: top crops + donut ──────────────────────────────
        html.Div(style={"display":"grid","gridTemplateColumns":"2fr 1fr","gap":"20px","marginBottom":"20px"}, children=[
            html.Div(dcc.Graph(id="top-crops",   config={"displayModeBar": False}), className="card"),
            html.Div(dcc.Graph(id="season-donut",config={"displayModeBar": False}), className="card"),
        ]),

        # ── ROW 3: state + area ───────────────────────────────────
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"20px","marginBottom":"20px"}, children=[
            html.Div(dcc.Graph(id="state-chart", config={"displayModeBar": False}), className="card"),
            html.Div(dcc.Graph(id="area-chart",  config={"displayModeBar": False}), className="card"),
        ]),

        # ── ROW 4: yield dist + corr heatmap ─────────────────────
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"20px","marginBottom":"20px"}, children=[
            html.Div(dcc.Graph(id="yield-dist",  config={"displayModeBar": False}), className="card"),
            html.Div(dcc.Graph(figure=make_corr_heatmap(), config={"displayModeBar": False}), className="card"),
        ]),

        # ── DIVIDER ───────────────────────────────────────────────
        html.Div(style={"borderTop": f"1px solid {BORDER}", "margin": "10px 0 24px",
                        "display":"flex","alignItems":"center","gap":"12px"}, children=[
            html.Span("MODEL EVALUATION", style={"color": MUTED, "fontSize": ".72rem",
                       "letterSpacing": "1.2px", "fontWeight": "600", "whiteSpace":"nowrap"}),
        ]),

        # ── ROW 5: model compare + pred vs actual ─────────────────
        html.Div(style={"display":"grid","gridTemplateColumns":"1fr 1fr","gap":"20px","marginBottom":"20px"}, children=[
            html.Div(dcc.Graph(figure=make_model_compare(), config={"displayModeBar": False}), className="card"),
            html.Div(dcc.Graph(figure=make_pred_actual(),   config={"displayModeBar": False}), className="card"),
        ]),

        # ── ROW 6: feature importance ─────────────────────────────
        html.Div(dcc.Graph(figure=make_feat_imp(), config={"displayModeBar": False}),
                 className="card", style={"marginBottom":"20px"}),

        # ── METRICS TABLE ─────────────────────────────────────────
        html.Div(style={
            "background": CARD, "border": f"1px solid {BORDER}", "borderRadius": "14px",
            "padding": "20px", "marginBottom": "20px",
        }, children=[
            html.H3("📋 Model Metrics Summary",
                    style={"fontSize": ".85rem", "color": MUTED, "marginBottom": "16px",
                           "textTransform": "uppercase", "letterSpacing": ".8px"}),
            html.Table(style={"width":"100%","borderCollapse":"collapse","fontSize":".88rem"}, children=[
                html.Thead(html.Tr([
                    html.Th("Model",  style={"textAlign":"left","padding":"10px","borderBottom":f"1px solid {BORDER}","color":MUTED}),
                    html.Th("R² Score",style={"padding":"10px","borderBottom":f"1px solid {BORDER}","color":MUTED}),
                    html.Th("MAE",    style={"padding":"10px","borderBottom":f"1px solid {BORDER}","color":MUTED}),
                    html.Th("RMSE",   style={"padding":"10px","borderBottom":f"1px solid {BORDER}","color":MUTED}),
                    html.Th("Verdict",style={"padding":"10px","borderBottom":f"1px solid {BORDER}","color":MUTED}),
                ])),
                html.Tbody([
                    html.Tr([
                        html.Td("Linear Regression", style={"padding":"10px","borderBottom":f"1px solid {BORDER}","fontWeight":"600"}),
                        html.Td(f"{results['Linear Regression']['R2']}", style={"padding":"10px","textAlign":"center","color":RED,"fontFamily":"DM Mono","borderBottom":f"1px solid {BORDER}"}),
                        html.Td(f"{results['Linear Regression']['MAE']}", style={"padding":"10px","textAlign":"center","fontFamily":"DM Mono","borderBottom":f"1px solid {BORDER}"}),
                        html.Td(f"{results['Linear Regression']['RMSE']}",style={"padding":"10px","textAlign":"center","fontFamily":"DM Mono","borderBottom":f"1px solid {BORDER}"}),
                        html.Td("❌ Underfit",style={"padding":"10px","textAlign":"center","color":RED,"borderBottom":f"1px solid {BORDER}"}),
                    ]),
                    html.Tr([
                        html.Td("Random Forest", style={"padding":"10px","borderBottom":f"1px solid {BORDER}","fontWeight":"700","color":GREEN}),
                        html.Td(f"{results['Random Forest']['R2']}", style={"padding":"10px","textAlign":"center","color":GREEN,"fontFamily":"DM Mono","fontWeight":"700","borderBottom":f"1px solid {BORDER}"}),
                        html.Td(f"{results['Random Forest']['MAE']}", style={"padding":"10px","textAlign":"center","color":GREEN,"fontFamily":"DM Mono","fontWeight":"700","borderBottom":f"1px solid {BORDER}"}),
                        html.Td(f"{results['Random Forest']['RMSE']}",style={"padding":"10px","textAlign":"center","color":GREEN,"fontFamily":"DM Mono","fontWeight":"700","borderBottom":f"1px solid {BORDER}"}),
                        html.Td("✅ Best Model",style={"padding":"10px","textAlign":"center","color":GREEN,"fontWeight":"700","borderBottom":f"1px solid {BORDER}"}),
                    ]),
                    html.Tr([
                        html.Td("Gradient Boosting",style={"padding":"10px","fontWeight":"600"}),
                        html.Td(f"{results['Gradient Boosting']['R2']}", style={"padding":"10px","textAlign":"center","color":YELLOW,"fontFamily":"DM Mono"}),
                        html.Td(f"{results['Gradient Boosting']['MAE']}", style={"padding":"10px","textAlign":"center","fontFamily":"DM Mono"}),
                        html.Td(f"{results['Gradient Boosting']['RMSE']}",style={"padding":"10px","textAlign":"center","fontFamily":"DM Mono"}),
                        html.Td("⚡ Good",style={"padding":"10px","textAlign":"center","color":YELLOW}),
                    ]),
                ]),
            ]),
        ]),

    ]),  # end padding div

    html.Footer("Crop Yield Prediction Dashboard  ·  India Agriculture (1997–2015)  ·  Built with Dash + Plotly + scikit-learn",
        style={"textAlign":"center","fontSize":".72rem","color":MUTED,
               "borderTop":f"1px solid {BORDER}","padding":"16px 40px"}),
])

# ─────────────────────────────────────────────────────────────────
# 7.  CALLBACKS — reactive charts driven by filters
# ─────────────────────────────────────────────────────────────────

def filter_df(states, seasons, crops, years):
    d = df.copy()
    if states:  d = d[d["State_Name"].isin(states)]
    if seasons: d = d[d["Season"].isin(seasons)]
    if crops:   d = d[d["Crop"].isin(crops)]
    if years:   d = d[(d["Crop_Year"] >= years[0]) & (d["Crop_Year"] <= years[1])]
    return d


@app.callback(
    Output("trend-chart",  "figure"),
    Output("season-bar",   "figure"),
    Output("top-crops",    "figure"),
    Output("season-donut", "figure"),
    Output("state-chart",  "figure"),
    Output("area-chart",   "figure"),
    Output("yield-dist",   "figure"),
    Input("state-filter",  "value"),
    Input("season-filter", "value"),
    Input("crop-filter",   "value"),
    Input("year-slider",   "value"),
)
def update_charts(states, seasons, crops, years):
    d = filter_df(states, seasons, crops, years)

    if d.empty:
        empty = go.Figure()
        empty.update_layout(**plotly_layout, title="No data for selected filters")
        return [empty]*7

    # Trend
    yt = d.groupby("Crop_Year")["Yield"].mean().reset_index()
    trend = go.Figure(go.Scatter(
        x=yt["Crop_Year"], y=yt["Yield"].round(2),
        mode="lines+markers", line=dict(color=GREEN, width=2.5),
        marker=dict(size=6), fill="tozeroy", fillcolor="rgba(0,229,160,.08)",
        hovertemplate="Year: %{x}<br>Yield: %{y:.2f}<extra></extra>",
    ))
    trend.update_layout(**plotly_layout,
        title=dict(text="📈 Avg Yield Trend", font=dict(size=13, color=TEXT)),
        xaxis_title="Year", yaxis_title="Yield (t/ha)")

    # Season bar
    sy = d.groupby("Season")["Yield"].mean().sort_values(ascending=False).reset_index()
    sbar = px.bar(sy, x="Season", y="Yield", color="Season",
                  color_discrete_sequence=PALETTE, text=sy["Yield"].round(2))
    sbar.update_traces(textposition="outside", marker_line_width=0)
    sbar.update_layout(**plotly_layout,
        title=dict(text="🌿 Avg Yield by Season", font=dict(size=13, color=TEXT)),
        showlegend=False, yaxis_title="Avg Yield (t/ha)")

    # Top crops
    tc = d.groupby("Crop")["Yield"].mean().sort_values(ascending=False).head(15).reset_index()
    tcrops = px.bar(tc, x="Yield", y="Crop", orientation="h",
                    color="Yield", color_continuous_scale=["#1e3a5f", GREEN])
    tcrops.update_layout(**plotly_layout,
        title=dict(text="🥇 Top 15 Crops by Avg Yield", font=dict(size=13, color=TEXT)),
        coloraxis_showscale=False, xaxis_title="Avg Yield (t/ha)", yaxis_title="",
        yaxis=dict(tickfont=dict(size=10), **{k:v for k,v in plotly_layout["yaxis"].items() if k not in ["tickfont"]}))

    # Donut
    sp = d.groupby("Season")["Production"].sum().reset_index()
    donut = go.Figure(go.Pie(
        labels=sp["Season"], values=sp["Production"],
        hole=0.6, marker_colors=PALETTE, textinfo="percent+label",
        hovertemplate="%{label}<br>%{value:.2e}<extra></extra>",
    ))
    donut.update_layout(**plotly_layout,
        title=dict(text="🌾 Production by Season", font=dict(size=13, color=TEXT)))

    # State
    sv = d.groupby("State_Name")["Yield"].mean().sort_values(ascending=False).head(12).reset_index()
    state_fig = px.bar(sv, x="State_Name", y="Yield", color="Yield",
                       color_continuous_scale=["#1e3a8a", BLUE])
    state_fig.update_layout(**plotly_layout,
        title=dict(text="🗺️ Top States by Avg Yield", font=dict(size=13, color=TEXT)),
        coloraxis_showscale=False, xaxis_title="", yaxis_title="Avg Yield (t/ha)",
        xaxis=dict(tickangle=-30, tickfont=dict(size=9), **{k:v for k,v in plotly_layout["xaxis"].items() if k not in ["tickangle","tickfont"]}))

    # Area
    ac = d.groupby("Crop")["Area"].sum().sort_values(ascending=False).head(10).reset_index()
    ac["Area_M"] = (ac["Area"]/1e6).round(1)
    area_fig = px.bar(ac, x="Area_M", y="Crop", orientation="h",
                      color="Area_M", color_continuous_scale=["#2d1b69", PURPLE])
    area_fig.update_layout(**plotly_layout,
        title=dict(text="🌱 Area Harvested — Top 10 Crops", font=dict(size=13, color=TEXT)),
        coloraxis_showscale=False, xaxis_title="Million Hectares", yaxis_title="",
        yaxis=dict(tickfont=dict(size=10), **{k:v for k,v in plotly_layout["yaxis"].items() if k not in ["tickfont"]}))

    # Yield distribution
    ydist = go.Figure(go.Histogram(
        x=d["Yield"], nbinsx=80,
        marker_color=BLUE, opacity=0.8,
        hovertemplate="Yield: %{x:.2f}<br>Count: %{y}<extra></extra>",
    ))
    ydist.update_layout(**plotly_layout,
        title=dict(text="📊 Yield Distribution", font=dict(size=13, color=TEXT)),
        xaxis_title="Yield (t/ha)", yaxis_title="Count", bargap=0.05)

    return trend, sbar, tcrops, donut, state_fig, area_fig, ydist


# ─────────────────────────────────────────────────────────────────
# 8.  RUN
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀  Dashboard ready →  http://127.0.0.1:8050\n")
    app.run(debug=True, port=8050)