"""Milvus连接与数据加载模块"""

import numpy as np
import pandas as pd
from pymilvus import connections, utility, Collection


def connect(host: str = "localhost", port: int = 19530) -> None:
    """连接Milvus"""
    connections.connect(alias="default", host=host, port=port)


def list_collections() -> list[str]:
    """列出所有collection"""
    return utility.list_collections()


def get_schema_info(collection_name: str) -> dict:
    """获取集合的schema信息，返回向量字段名和标量字段列表"""
    coll = Collection(collection_name)
    vec_field = None
    scalar_fields = []
    for f in coll.schema.fields:
        if f.dtype.name in ("FLOAT_VECTOR", "FLOAT16_VECTOR", "BFLOAT16_VECTOR", "SPARSE_FLOAT_VECTOR"):
            vec_field = f.name
        elif f.is_primary and f.auto_id:
            continue
        else:
            scalar_fields.append(f.name)
    if vec_field is None:
        raise ValueError(f"集合 {collection_name} 中未找到向量类型字段")
    return {"vec_field": vec_field, "scalar_fields": scalar_fields}


def load_collection_data(collection_name: str, sample_size: int = 0) -> tuple[np.ndarray, pd.DataFrame]:
    """
    从Milvus加载向量数据和元数据，使用query_iterator游标方式分批获取

    参数:
        collection_name: collection名称
        sample_size: 采样数量，0表示全量

    返回:
        vectors: (n, dim) 的numpy数组
        meta_df: 元数据DataFrame
    """
    coll = Collection(collection_name)
    coll.load()

    schema_info = get_schema_info(collection_name)
    vec_field = schema_info["vec_field"]
    scalar_fields = schema_info["scalar_fields"]

    total = coll.num_entities
    if sample_size > 0 and sample_size < total:
        limit = sample_size
    else:
        limit = total

    all_fields = [vec_field] + scalar_fields
    batch_size = 5000
    vectors_list = []
    meta_rows = []
    loaded = 0

    # 使用query_iterator游标迭代，无offset限制
    iterator = coll.query_iterator(
        expr="",
        output_fields=all_fields,
        batch_size=batch_size,
        limit=limit,
    )

    while True:
        batch = iterator.next()
        if not batch:
            break

        for row in batch:
            vec = row.get(vec_field)
            if vec is not None:
                vectors_list.append(vec)
                meta_row = {f: row.get(f) for f in scalar_fields}
                meta_rows.append(meta_row)

        loaded += len(batch)
        if loaded >= limit:
            break

    iterator.close()

    vectors = np.array(vectors_list, dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)

    return vectors, meta_df
