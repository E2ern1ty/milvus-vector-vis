"""Milvus向量可视化 - Streamlit主应用"""

import streamlit as st
import plotly.express as px
import numpy as np

from milvus_connector import connect, list_collections, load_collection_data, get_schema_info
from visualizer import run_tsne, run_umap, build_plot_df


# 模块级缓存函数，避免每次rerun重新定义导致缓存失效
@st.cache_data(show_spinner="从Milvus加载数据中...")
def cached_load(_host, _port, coll_name, sample_size):
    connect(host=_host, port=_port)
    vectors, meta_df = load_collection_data(coll_name, sample_size)
    return vectors, meta_df


@st.cache_data(show_spinner="降维计算中...")
def cached_reduce(vectors, method, **kwargs):
    if method == "t-SNE":
        return run_tsne(vectors, **kwargs)
    else:
        return run_umap(vectors, **kwargs)


st.set_page_config(page_title="Milvus向量可视化", layout="wide")
st.title("Milvus 向量可视化")

# ========== 侧边栏配置 ==========
with st.sidebar:
    st.header("连接配置")
    host = st.text_input("Milvus地址", value="localhost")
    port = st.number_input("端口", value=19530, min_value=1, max_value=65535)

    if st.button("连接", type="primary"):
        with st.spinner("连接中..."):
            try:
                connect(host=host, port=port)
                st.session_state["connected"] = True
                st.session_state["collections"] = list_collections()
                st.success("连接成功")
            except Exception as e:
                st.error(f"连接失败: {e}")

    if not st.session_state.get("connected"):
        st.info("请先连接Milvus")
        st.stop()

    # 选择collection
    collections = st.session_state.get("collections", [])
    coll_name = st.selectbox("选择Collection", collections)

    # 采样设置
    st.header("数据设置")
    use_full = st.checkbox("全量加载", value=True)
    sample_size = 0
    if not use_full:
        sample_size = st.number_input("采样数量", value=5000, min_value=100, max_value=200000)

    # 降维方式
    st.header("降维设置")
    method = st.radio("降维方式", ["t-SNE", "UMAP"], horizontal=True)

    if method == "t-SNE":
        perplexity = st.slider("Perplexity", 5, 100, 30,
                               help="越大越关注全局结构，越小越关注局部结构")
        learning_rate = st.slider("Learning Rate", 10.0, 1000.0, 200.0)
    else:
        n_neighbors = st.slider("n_neighbors", 2, 200, 15,
                                help="越大越关注全局结构")
        min_dist = st.slider("min_dist", 0.0, 0.99, 0.1,
                             help="越小点越紧凑，越大点越分散")

    # 着色字段（加载前先显示占位）
    st.header("可视化设置")
    color_field = st.selectbox("着色字段", ["加载数据后可选"], index=0)

    # 加载按钮
    if st.button("加载数据并降维", type="primary"):
        st.session_state["trigger_load"] = True

# ========== 主区域 ==========
if not st.session_state.get("trigger_load"):
    st.info("请在左侧配置参数后点击「加载数据并降维」")
    st.stop()

vectors, meta_df = cached_load(host, port, coll_name, sample_size)

# 动态获取可用于着色的字段（排除数值型唯一值过多的列）
color_candidates = []
for col in meta_df.columns:
    nunique = meta_df[col].nunique()
    # 类别型或低基数字段适合着色
    if nunique <= 200 and meta_df[col].dtype == object or nunique <= 50:
        color_candidates.append(col)

if not color_candidates:
    color_candidates = list(meta_df.columns[:5])

# 重新渲染着色字段选择
with st.sidebar:
    color_field = st.selectbox("着色字段", color_candidates, index=0)

if method == "t-SNE":
    coords = cached_reduce(vectors, "t-SNE",
                           perplexity=perplexity, learning_rate=learning_rate)
else:
    coords = cached_reduce(vectors, "UMAP",
                           n_neighbors=n_neighbors, min_dist=min_dist)

plot_df = build_plot_df(coords, meta_df)

# ========== 统计信息 ==========
st.sidebar.success(f"已加载 {len(vectors):,} 条，维度 {vectors.shape[1]}")

st.subheader("数据统计")
col1, col2, col3 = st.columns(3)
col1.metric("数据总量", f"{len(plot_df):,}")
col2.metric("向量维度", f"{vectors.shape[1]}")
col3.metric("元数据字段数", f"{len(meta_df.columns)}")

# ========== 散点图 ==========
st.subheader("向量空间可视化")

# 动态生成hover字段（排除x/y，取前6个）
hover_candidates = [c for c in meta_df.columns if c not in ("x", "y")]
hover_data = hover_candidates[:6]

fig = px.scatter(
    plot_df,
    x="x", y="y",
    color=color_field,
    hover_data=hover_data,
    title=f"{method} 降维可视化 - {coll_name}",
    width=1200, height=700,
    opacity=0.7,
)

fig.update_traces(marker=dict(size=3))
fig.update_layout(
    legend_title_text=color_field,
    legend_itemsizing="constant",
)

st.plotly_chart(fig, use_container_width=True)

# ========== 数据预览 ==========
st.subheader("数据预览")
show_cols = [c for c in meta_df.columns if c not in ("x", "y")][:10]
st.dataframe(plot_df[show_cols].head(100), use_container_width=True, height=300)
