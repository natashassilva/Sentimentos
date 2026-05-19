import re
import io
from collections import defaultdict
from pathlib import Path

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from transformers import pipeline

# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Análise de Sentimentos 2025",
    page_icon="🧠",
    layout="wide",
)

# ── Constantes ────────────────────────────────────────────────────────────────
NOME_MODELO = "nlptown/bert-base-multilingual-uncased-sentiment"

MAPA_ESTRELAS = {
    1: "Muito Negativo 😠",
    2: "Negativo 😞",
    3: "Neutro / Misto 😐",
    4: "Positivo 🙂",
    5: "Muito Positivo 😄",
}

CORES = ["#d32f2f", "#f57c00", "#fbc02d", "#388e3c", "#1976d2"]

# ── Carregamento do modelo (com cache) ────────────────────────────────────────
@st.cache_resource(show_spinner="⏳ Carregando modelo BERT multilíngue (~700 MB, apenas na 1ª vez)...")
def carregar_modelo():
    return pipeline(
        "sentiment-analysis",
        model=NOME_MODELO,
        truncation=True,
        max_length=512,
    )

# ── Funções auxiliares ────────────────────────────────────────────────────────
def extrair_estrelas(label: str) -> int:
    match = re.search(r"(\d)", label)
    return int(match.group(1)) if match else 3

def limpar_frase(texto: str) -> str:
    return texto.strip().rstrip(".")

def analisar_frases(analyzer, frases: list[str]) -> list[dict]:
    resultados = []
    for frase in frases:
        if not frase.strip():
            continue
        try:
            res = analyzer(frase)[0]
            estrelas = extrair_estrelas(res["label"])
            resultados.append({
                "frase": frase,
                "estrelas": estrelas,
                "categoria": MAPA_ESTRELAS[estrelas],
                "confiança": res["score"],
            })
        except Exception as e:
            resultados.append({
                "frase": frase,
                "estrelas": 0,
                "categoria": f"Erro: {e}",
                "confiança": 0.0,
            })
    return resultados

def gerar_graficos(resultados: list[dict]) -> plt.Figure:
    contagem = defaultdict(int)
    for r in resultados:
        if r["estrelas"] > 0:
            contagem[r["estrelas"]] += 1

    estrelas_lista = list(range(1, 6))
    totais_lista = [contagem[e] for e in estrelas_lista]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Análise de Sentimentos — Distribuição por Estrelas", fontsize=14)

    # Barras
    bars = axes[0].bar(
        estrelas_lista, totais_lista,
        color=CORES, edgecolor="white", width=0.6
    )
    axes[0].set_xlabel("Estrelas")
    axes[0].set_ylabel("Quantidade de Frases")
    axes[0].set_title("Quantidade por Categoria")
    axes[0].set_xticks(estrelas_lista)
    axes[0].set_xticklabels([f"{e}⭐" for e in estrelas_lista])
    for bar, valor in zip(bars, totais_lista):
        if valor > 0:
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                str(valor),
                ha="center", va="bottom", fontweight="bold",
            )

    # Pizza
    dados_pizza = [(e, t) for e, t in zip(estrelas_lista, totais_lista) if t > 0]
    if dados_pizza:
        estrelas_p = [d[0] for d in dados_pizza]
        totais_p = [d[1] for d in dados_pizza]
        cores_p = [CORES[e - 1] for e in estrelas_p]
        rotulos_p = [f"{e}★ ({t})" for e, t in dados_pizza]
        axes[1].pie(
            totais_p, labels=rotulos_p, colors=cores_p,
            autopct="%1.1f%%", startangle=90, pctdistance=0.75,
        )
    axes[1].set_title("Proporção por Categoria")

    plt.tight_layout()
    return fig

# ── Interface principal ───────────────────────────────────────────────────────
st.title("🧠 Análise de Sentimentos com Transformers")
st.markdown(
    """
    **Modelo:** `nlptown/bert-base-multilingual-uncased-sentiment`  
    Classifica textos em **1 a 5 estrelas** usando BERT multilíngue pré-treinado.  
    Funciona bem em **português**, inglês, espanhol, francês, alemão e holandês.
    """
)

st.divider()

# Carregar modelo
analyzer = carregar_modelo()
st.success("✅ Modelo carregado e pronto para uso.")

# ── Abas de entrada ───────────────────────────────────────────────────────────
aba_digitar, aba_arquivo = st.tabs(["✏️ Digitar frases", "📂 Upload de arquivo .txt"])

frases_para_analisar: list[str] = []

with aba_digitar:
    st.markdown("Digite uma ou mais frases, **uma por linha**:")
    texto_input = st.text_area(
        label="Frases",
        height=200,
        placeholder=(
            "Estou muito feliz com o atendimento, foi excelente!\n"
            "O serviço foi horrível, estou muito insatisfeito.\n"
            "Não sei como me sinto sobre isso."
        ),
    )
    if st.button("🔍 Analisar frases digitadas", use_container_width=True):
        linhas = [limpar_frase(l) for l in texto_input.splitlines() if l.strip()]
        if linhas:
            frases_para_analisar = linhas
        else:
            st.warning("⚠️ Digite ao menos uma frase.")

with aba_arquivo:
    st.markdown("Faça o upload de um arquivo `.txt` com **uma opinião por linha**.")
    arquivo = st.file_uploader("Selecionar arquivo", type=["txt"])
    if arquivo is not None:
        conteudo = arquivo.read().decode("utf-8", errors="replace")
        linhas = [limpar_frase(l) for l in conteudo.splitlines() if l.strip()]
        st.info(f"📄 {len(linhas)} frase(s) encontrada(s) no arquivo.")
        if st.button("🔍 Analisar arquivo", use_container_width=True):
            frases_para_analisar = linhas

# ── Processamento e exibição dos resultados ───────────────────────────────────
if frases_para_analisar:
    with st.spinner(f"Analisando {len(frases_para_analisar)} frase(s)..."):
        resultados = analisar_frases(analyzer, frases_para_analisar)

    st.divider()
    st.subheader("📊 Resultados")

    # Métricas resumidas
    validos = [r for r in resultados if r["estrelas"] > 0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total analisado", len(validos))
    col2.metric(
        "Positivos (4-5 ⭐)",
        sum(1 for r in validos if r["estrelas"] >= 4),
    )
    col3.metric(
        "Neutros (3 ⭐)",
        sum(1 for r in validos if r["estrelas"] == 3),
    )
    col4.metric(
        "Negativos (1-2 ⭐)",
        sum(1 for r in validos if r["estrelas"] <= 2),
    )

    # Gráficos
    if validos:
        fig = gerar_graficos(validos)
        st.pyplot(fig)
        plt.close(fig)

    # Tabela detalhada
    st.subheader("📋 Detalhes por frase")
    df = pd.DataFrame(resultados)
    df["confiança"] = df["confiança"].map(lambda x: f"{x:.2%}")
    df["estrelas_visual"] = df["estrelas"].apply(
        lambda e: "⭐" * e if e > 0 else "—"
    )
    df_exibir = df[["frase", "estrelas_visual", "categoria", "confiança"]].rename(
        columns={
            "frase": "Frase",
            "estrelas_visual": "Estrelas",
            "categoria": "Categoria",
            "confiança": "Confiança",
        }
    )
    st.dataframe(df_exibir, use_container_width=True, hide_index=True)

    # Download CSV
    csv_bytes = df[["frase", "estrelas", "categoria", "confiança"]].to_csv(
        index=False, encoding="utf-8-sig"
    ).encode("utf-8-sig")
    st.download_button(
        label="⬇️ Baixar resultados em CSV",
        data=csv_bytes,
        file_name="resultados_sentimento.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ── Rodapé ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Sentimento 2025 · Modelo: nlptown/bert-base-multilingual-uncased-sentiment · Powered by 🤗 Transformers + Streamlit")
