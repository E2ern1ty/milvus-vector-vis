# Milvus Vector Vis

基于 Streamlit 的 Milvus 向量可视化工具，支持 t-SNE / UMAP 降维与交互式散点图，自动适配任意 Collection Schema。

<img width="1920" height="838" alt="image" src="https://github.com/user-attachments/assets/945e7d7c-ab88-4a80-b654-b5eb050b6f3a" />

## 功能特性

- **自动适配 Schema** — 自动检测向量字段与标量字段，无需硬编码字段名
- **t-SNE / UMAP 降维** — 可调 perplexity、learning_rate、n_neighbors、min_dist 等参数
- **交互式散点图** — 基于 Plotly，支持缩放、悬停查看详情、按字段着色
- **采样加载** — 支持全量或按数量采样，适应大规模数据集
- **结果缓存** — 加载与降维结果自动缓存，避免重复计算

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动应用

```bash
streamlit run app.py
```

打开浏览器访问 `http://localhost:8501`，在侧边栏输入 Milvus 地址并连接即可。

## 使用说明

1. **连接 Milvus** — 在侧边栏填写地址和端口，点击「连接」
2. **选择 Collection** — 从下拉列表中选择要可视化的集合
3. **配置参数** — 选择降维方式（t-SNE / UMAP）并调整参数
4. **加载数据** — 点击「加载数据并降维」
5. **交互探索** — 在散点图中缩放、悬停、按字段着色，查看数据分布

## 项目结构

```
├── app.py                # Streamlit 主应用
├── milvus_connector.py   # Milvus 连接与数据加载
├── visualizer.py         # t-SNE / UMAP 降维与绘图数据处理
├── requirements.txt      # Python 依赖
└── README.md
```

## 技术栈

- [Streamlit](https://streamlit.io/) — Web 界面
- [PyMilvus](https://github.com/milvus-io/pymilvus) — Milvus Python SDK
- [scikit-learn](https://scikit-learn.org/) — t-SNE 降维
- [UMAP](https://github.com/lmcinnes/umap) — UMAP 降维
- [Plotly](https://plotly.com/python/) — 交互式图表

## License

MIT
