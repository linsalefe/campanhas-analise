# -*- coding: utf-8 -*-
"""
Análise de Campanhas (visão geral e mensal por período) — pronto para rodar

O que este script faz:
- Lê 3 CSVs do Facebook Ads (detecção de separador e encoding)
- Normaliza datas (usa "Término dos relatórios" como referência do período)
- Calcula métricas (Investimento, Faturamento, Leads, CTR, CPC, CPM, ROI)
- Gera tabelas resumo (geral + mensal)
- Exporta gráficos em PNG (matplotlib/seaborn)
- Gera dashboard HTML interativo (Plotly)

Como rodar (exemplo):
    python analisar_campanhas.py \
        --csv1 "/mnt/data/Campanha AB.csv" \
        --csv2 "/mnt/data/Campanha Gestão.csv" \
        --csv3 "/mnt/data/Campanha Pós Psicologia .csv"

Saídas:
- ./reports/figures/*.png
- ./reports/dashboard.html
- ./reports/resumos/*.csv (tabelas-resultado)
"""

import argparse
import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import chardet
from dateutil import parser as dtparse

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.io as pio

# ---------- Configs de visual ----------
sns.set_theme(style="whitegrid")
sns.set_palette("colorblind")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 9

pio.templates.default = "plotly_white"


# ---------- Utils de IO ----------
def detect_encoding(file_path: str) -> str:
    with open(file_path, "rb") as f:
        raw = f.read(50000)
    result = chardet.detect(raw)
    return result.get("encoding") or "utf-8"


def try_read_csv(file_path: str) -> tuple[pd.DataFrame, str, str]:
    enc = detect_encoding(file_path)
    for sep in [",", ";"]:
        try:
            df = pd.read_csv(file_path, encoding=enc, sep=sep)
            # consideramos válido se tiver mais de 1 coluna
            if df.shape[1] > 1:
                return df, sep, enc
        except Exception:
            pass
    # fallback
    df = pd.read_csv(file_path, encoding="latin-1", sep=";")
    return df, ";", "latin-1"


# ---------- Normalização ----------
def to_datetime_safe(s):
    def _parse_one(x):
        if pd.isna(x):
            return pd.NaT
        try:
            return dtparse.parse(str(x), dayfirst=False, yearfirst=True)
        except Exception:
            # nova tentativa com dayfirst=True
            try:
                return dtparse.parse(str(x), dayfirst=True, yearfirst=False)
            except Exception:
                return pd.NaT
    return s.apply(_parse_one)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # cria um mapeamento "flexível" para nomes comuns das exportações do Ads
    colmap = {
        "Início dos relatórios": "dt_inicio",
        "Término dos relatórios": "dt_fim",
        "Nome do conjunto de anúncios": "conjunto",
        "Resultados": "resultados",
        "Indicador de resultados": "indicador_resultados",
        "Faturamento": "faturamento",
        "Veiculação do conjunto de anúncios": "veiculacao",
        "Orçamento do conjunto de anúncios": "orcamento",
        "Tipo de orçamento do conjunto de anúncios": "tipo_orcamento",
        "Valor usado (BRL)": "investimento",
        "Alcance": "alcance",
        "Impressões": "impressoes",
        "Cliques no link": "cliques_link",
        "Frequência": "frequencia",
        "Visualizações da página de destino": "vpl",
        "Compras": "compras",
        "Leads": "leads",
        "CTR (todos)": "ctr",
        "CPC (custo por clique no link) (BRL)": "cpc",
        "CPM (custo por 1.000 impressões) (BRL)": "cpm",
        "Configuração de atribuição": "atribuicao",
        "Término": "termino_status",
    }

    # Renomeia só o que existir
    rename_map = {c: colmap[c] for c in df.columns if c in colmap}
    df = df.rename(columns=rename_map).copy()

    # Datas
    if "dt_inicio" in df.columns:
        df["dt_inicio"] = to_datetime_safe(df["dt_inicio"])
    if "dt_fim" in df.columns:
        df["dt_fim"] = to_datetime_safe(df["dt_fim"])

    # Numéricos
    for numcol in ["investimento", "faturamento", "alcance", "impressoes",
                   "cliques_link", "frequencia", "compras", "leads",
                   "ctr", "cpc", "cpm", "vpl"]:
        if numcol in df.columns:
            df[numcol] = pd.to_numeric(df[numcol], errors="coerce")

    # Ajuste CTR: se vier como fração (0.012), vira %; se já vier 1.2.. também fica %
    if "ctr" in df.columns:
        # Heurística: se mediana <= 1, assume fração e multiplica por 100
        med = df["ctr"].median(skipna=True)
        if pd.notna(med) and med <= 1:
            df["ctr"] = df["ctr"] * 100.0

    # Preenche ausências numéricas onde faz sentido
    for fill0 in ["investimento", "faturamento", "alcance", "impressoes",
                  "cliques_link", "compras", "leads", "cpc", "cpm", "vpl"]:
        if fill0 in df.columns:
            df[fill0] = df[fill0].fillna(0)

    return df


def ensure_dirs():
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    Path("reports/resumos").mkdir(parents=True, exist_ok=True)


# ---------- Métricas e agregações ----------
def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "investimento" not in out.columns:
        out["investimento"] = 0.0
    if "faturamento" not in out.columns:
        out["faturamento"] = 0.0

    # ROI = faturamento / investimento
    out["roi"] = np.where(out["investimento"] > 0, out["faturamento"] / out["investimento"], np.nan)

    # CPM, CPC e CTR já podem vir prontos; se faltar, tentamos derivar
    if "cpm" not in out.columns and "impressoes" in out.columns:
        out["cpm"] = np.where(out["impressoes"] > 0, (out["investimento"] / out["impressoes"]) * 1000, np.nan)
    if "cpc" not in out.columns and "cliques_link" in out.columns:
        out["cpc"] = np.where(out["cliques_link"] > 0, out["investimento"] / out["cliques_link"], np.nan)
    if "ctr" not in out.columns and {"cliques_link", "impressoes"}.issubset(out.columns):
        out["ctr"] = np.where(out["impressoes"] > 0, (out["cliques_link"] / out["impressoes"]) * 100, np.nan)

    # Período referência: dt_fim (se não existir, tenta dt_inicio)
    if "dt_fim" in out.columns:
        out["periodo_data"] = out["dt_fim"]
    elif "dt_inicio" in out.columns:
        out["periodo_data"] = out["dt_inicio"]
    else:
        out["periodo_data"] = pd.NaT

    # Mês de referência
    out["periodo_mes"] = out["periodo_data"].dt.to_period("M").astype(str)
    out["ano_mes"] = out["periodo_data"].dt.to_period("M").dt.to_timestamp()

    return out


AGG_NUMS = ["investimento", "faturamento", "leads", "cliques_link", "impressoes", "alcance", "vpl"]
AGG_MEANS = ["ctr", "cpc", "cpm", "roi"]


def aggregate_monthly(df: pd.DataFrame, by_cols: list[str]) -> pd.DataFrame:
    """
    Aggrega por mês e (opcionalmente) por campanha.
    Soma métricas de volume e faz média das taxas.
    """
    group_cols = by_cols + ["ano_mes", "periodo_mes"]
    agg_dict = {c: "sum" for c in AGG_NUMS if c in df.columns}
    agg_dict.update({c: "mean" for c in AGG_MEANS if c in df.columns})

    g = df.groupby(group_cols, dropna=False).agg(agg_dict).reset_index()

    # Recalcular ROI com base nos totais do mês/campanha (mais fiel)
    if {"faturamento", "investimento"}.issubset(g.columns):
        g["roi"] = np.where(g["investimento"] > 0, g["faturamento"] / g["investimento"], np.nan)

    # Ordenação por data
    g = g.sort_values(["ano_mes"] + by_cols)
    return g


def aggregate_overall(df: pd.DataFrame, by_cols: list[str]) -> pd.DataFrame:
    """
    Agrega todo o período.
    - Se by_cols tiver chaves: 1 linha por chave.
    - Se by_cols for [], retorna uma única linha geral (sem groupby).
    """
    agg_dict = {c: "sum" for c in AGG_NUMS if c in df.columns}
    agg_dict.update({c: "mean" for c in AGG_MEANS if c in df.columns})

    if by_cols:
        g = df.groupby(by_cols, dropna=False).agg(agg_dict).reset_index()
    else:
        g = pd.DataFrame([df.agg(agg_dict)]).reset_index(drop=True)

    if {"faturamento", "investimento"}.issubset(g.columns):
        g["roi"] = np.where(g["investimento"] > 0, g["faturamento"] / g["investimento"], np.nan)

    return g


# ---------- Gráficos (PNG com Matplotlib/Seaborn) ----------
def save_line_metric_monthly(dfm: pd.DataFrame, hue: str, y: str, title: str, fname: str, ylabel: str):
    plt.figure(figsize=(8.8, 4.8))
    for key, sub in dfm.groupby(hue):
        sub = sub.sort_values("ano_mes")
        plt.plot(sub["ano_mes"], sub[y], marker="o", label=str(key))
        # rótulos opcionais para leitura (apenas nos pontos finais)
        if not sub.empty:
            plt.text(sub["ano_mes"].iloc[-1], sub[y].iloc[-1], f"{sub[y].iloc[-1]:.0f}" if y in ["leads", "cliques_link", "impressoes", "alcance"] else f"{sub[y].iloc[-1]:.2f}",
                     fontsize=8, ha="left", va="bottom")
    plt.title(title)
    plt.xlabel("Mês")
    plt.ylabel(ylabel)
    plt.legend(title=hue, loc="best")
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight")
    plt.close()


def save_bar_compare_monthly(dfm: pd.DataFrame, x: str, y: str, hue: str, title: str, fname: str, ylabel: str):
    plt.figure(figsize=(9.5, 5))
    sns.barplot(data=dfm, x=x, y=y, hue=hue)
    # Rótulos de valor no topo das barras
    for p in plt.gca().patches:
        h = p.get_height()
        if np.isfinite(h):
            plt.gca().annotate(f"{h:.0f}" if y in ["leads", "cliques_link", "impressoes", "alcance"] else f"{h:.2f}",
                               (p.get_x() + p.get_width()/2, h),
                               ha="center", va="bottom", fontsize=8, rotation=0, xytext=(0, 3), textcoords="offset points")
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(ylabel)
    plt.legend(title=hue, loc="best")
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight")
    plt.close()


def save_bar_roi_overall(dfo: pd.DataFrame, hue_col: str, title: str, fname: str):
    dfo = dfo.copy()
    dfo = dfo.sort_values("roi", ascending=False)
    plt.figure(figsize=(7.5, 4.8))
    ax = sns.barplot(data=dfo, x=hue_col, y="roi")
    for p in ax.patches:
        h = p.get_height()
        if np.isfinite(h):
            ax.annotate(f"{h:.2f}x", (p.get_x() + p.get_width()/2, h), ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    plt.title(title)
    plt.xlabel("")
    plt.ylabel("ROI (Faturamento / Investimento)")
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight")
    plt.close()


# ---------- Dashboard (Plotly) ----------
def build_dashboard_html(df_month: pd.DataFrame, df_overall: pd.DataFrame, camp_col: str, out_html: str):
    # Linhas: Leads por mês por campanha
    fig_leads = px.line(
        df_month, x="ano_mes", y="leads", color=camp_col,
        markers=True, title="Série Temporal — Leads por Mês por Campanha",
        labels={"ano_mes": "Mês", "leads": "Leads", camp_col: "Campanha"},
    )
    fig_leads.update_layout(legend_title_text="Campanha", margin=dict(l=30, r=30, t=50, b=30))

    # Barras: Investimento vs Faturamento por mês (empilhado por campanha)
    df_if = df_month.melt(
        id_vars=["ano_mes", "periodo_mes", camp_col],
        value_vars=["investimento", "faturamento"],
        var_name="metrica", value_name="valor"
    )
    fig_if = px.bar(
        df_if, x="ano_mes", y="valor", color="metrica", facet_row=camp_col,
        title="Investimento x Faturamento — Mês (por Campanha)",
        labels={"ano_mes": "Mês", "valor": "R$"},
        barmode="group", height=400 + 180 * df_if[camp_col].nunique()
    )
    fig_if.update_layout(margin=dict(l=30, r=30, t=60, b=30))

    # Barras: ROI por campanha (período total)
    fig_roi = px.bar(
        df_overall.sort_values("roi", ascending=False),
        x=camp_col, y="roi", title="ROI por Campanha — Período Completo",
        labels={"roi": "ROI (Faturamento / Investimento)", camp_col: "Campanha"},
        text=df_overall.sort_values("roi", ascending=False)["roi"].map(lambda v: f"{v:.2f}x")
    )
    fig_roi.update_traces(textposition="outside")
    fig_roi.update_layout(margin=dict(l=30, r=30, t=50, b=30))

    # Exporta HTML com as figuras empilhadas
    from pathlib import Path
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Salva um HTML com as 3 seções
    html_parts = [
        "<h1>Dashboard de Campanhas — Visão Geral e Mensal</h1>",
        "<p>Interativo: passe o mouse nos gráficos para ver detalhes. Use a legenda para filtrar.</p>",
        fig_leads.to_html(full_html=False, include_plotlyjs="cdn"),
        "<hr/>",
        fig_if.to_html(full_html=False, include_plotlyjs=False),
        "<hr/>",
        fig_roi.to_html(full_html=False, include_plotlyjs=False),
    ]
    out.write_text("\n".join(html_parts), encoding="utf-8")


# ---------- Pipeline ----------
def main():
    parser = argparse.ArgumentParser(description="Análise mensal e geral de 3 CSVs de campanhas (Facebook Ads).")
    parser.add_argument("--csv1", required=True, help="Caminho do CSV 1")
    parser.add_argument("--csv2", required=True, help="Caminho do CSV 2")
    parser.add_argument("--csv3", required=True, help="Caminho do CSV 3")
    parser.add_argument("--camp1", default="Campanha 1", help="Nome amigável da campanha 1")
    parser.add_argument("--camp2", default="Campanha 2", help="Nome amigável da campanha 2")
    parser.add_argument("--camp3", default="Campanha 3", help="Nome amigável da campanha 3")
    args = parser.parse_args()

    ensure_dirs()

    # Lê cada CSV com detecção de sep/encoding
    dfs = []
    for path, cname in [(args.csv1, args.camp1), (args.csv2, args.camp2), (args.csv3, args.camp3)]:
        raw_df, sep, enc = try_read_csv(path)
        print(f"[OK] Leitura de '{path}'  sep='{sep}'  enc='{enc}'  shape={raw_df.shape}")
        df = normalize_columns(raw_df)
        df["campanha"] = cname
        df = add_derived_metrics(df)
        dfs.append(df)

    # Concatena tudo
    base = pd.concat(dfs, ignore_index=True)

    # --- Visão mensal principal ---
    df_month = aggregate_monthly(base, by_cols=["campanha"])
    df_month.to_csv("reports/resumos/mensal_por_campanha.csv", index=False, encoding="utf-8")

    # --- Visão geral (todo o período) ---
    df_overall = aggregate_overall(base, by_cols=["campanha"])
    df_overall_total = aggregate_overall(base, by_cols=[])  # uma linha geral
    df_overall.to_csv("reports/resumos/geral_por_campanha.csv", index=False, encoding="utf-8")
    df_overall_total.to_csv("reports/resumos/geral_periodo_total.csv", index=False, encoding="utf-8")

    # --- Gráficos PNG ---
    # 1) Série temporal de Leads por mês por campanha
    if "leads" in df_month.columns and not df_month.empty:
        save_line_metric_monthly(
            df_month, hue="campanha", y="leads",
            title="Série Temporal — Leads por Mês (por Campanha)",
            fname="reports/figures/serie_leads_mensal.png",
            ylabel="Leads"
        )

    # 2) Barras comparativas: Investimento por mês por campanha
    if {"investimento", "campanha", "periodo_mes"}.issubset(df_month.columns) and not df_month.empty:
        save_bar_compare_monthly(
            df_month, x="periodo_mes", y="investimento", hue="campanha",
            title="Investimento por Mês — por Campanha",
            fname="reports/figures/investimento_mensal_por_campanha.png",
            ylabel="Investimento (R$)"
        )

    # 3) ROI por campanha (período total)
    if "roi" in df_overall.columns and not df_overall.empty:
        save_bar_roi_overall(
            df_overall, hue_col="campanha",
            title="ROI por Campanha — Período Completo",
            fname="reports/figures/roi_por_campanha.png"
        )

    # --- Dashboard HTML (interativo) ---
    build_dashboard_html(
        df_month=df_month,
        df_overall=df_overall,
        camp_col="campanha",
        out_html="reports/dashboard.html"
    )

    # --- Sumário executivo no console ---
    print("\n=== SUMÁRIO EXECUTIVO (Período Completo) ===")
    tot = df_overall_total.iloc[0].to_dict()
    inv = float(tot.get("investimento", 0.0))
    fat = float(tot.get("faturamento", 0.0))
    leads = int(tot.get("leads", 0))
    roi = tot.get("roi", np.nan)
    cpc = tot.get("cpc", np.nan)
    cpm = tot.get("cpm", np.nan)
    ctr = tot.get("ctr", np.nan)

    def fmt(v, money=False):
        if pd.isna(v): return "-"
        if money: return f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        if isinstance(v, (int, np.integer)): return f"{v:d}"
        return f"{v:.2f}"

    print(f"Investimento total: {fmt(inv, money=True)}")
    print(f"Faturamento total:  {fmt(fat, money=True)}")
    print(f"Leads totais:       {fmt(leads)}")
    print(f"ROI total:          {fmt(roi)}x")
    print(f"CPC médio:          {fmt(cpc, money=True)}")
    print(f"CPM médio:          {fmt(cpm, money=True)}")
    print(f"CTR média:          {fmt(ctr)}%")

    print("\nSaídas geradas:")
    print(" - reports/resumos/mensal_por_campanha.csv")
    print(" - reports/resumos/geral_por_campanha.csv")
    print(" - reports/resumos/geral_periodo_total.csv")
    print(" - reports/figures/serie_leads_mensal.png")
    print(" - reports/figures/investimento_mensal_por_campanha.png")
    print(" - reports/figures/roi_por_campanha.png")
    print(" - reports/dashboard.html")

if __name__ == "__main__":
    main()
