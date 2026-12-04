

"""
features.py
========================
Для кожного CV/вакансії будує:
    graph_vector = concat(mean(skill_vectors_present), position_vector(title))
а потім гібридний вектор = L2norm(SBERT_text) ++ L2norm(graph_vector),
де кожна частина нормалізується ОКРЕМО, щоб різниця масштабів між
модальностями не змушувала мережу ігнорувати одну з них.
"""

import numpy as np

from data_processing import parse_skills, normalize_title


def _l2(v, eps=1e-8):
    n = np.linalg.norm(v)
    return v / (n + eps)


def compute_graph_vector(skills_text, title, skill_store, position_store):
    tokens = parse_skills(skills_text)
    present = [t for t in tokens if t in skill_store]
    skill_vec = np.mean([skill_store.get(t) for t in present], axis=0) \
        if present else np.zeros(skill_store.dimensions, dtype=np.float32)

    title_key = normalize_title(title)
    pos_vec = position_store.get(title_key) if title_key else \
        np.zeros(position_store.dimensions, dtype=np.float32)

    return np.concatenate([skill_vec, pos_vec]).astype(np.float32)


def build_hybrid_embeddings(df_cv, df_vac, cv_text_emb, vac_text_emb,
                             skill_store, position_store,
                             cv_skills_col='skills', vac_skills_col='text_features',
                             cv_title_col=None, vac_title_col='title'):
    print("Побудова гібридних векторів...")

    cv_graph = np.stack([
        compute_graph_vector(
            row[cv_skills_col],
            row[cv_title_col] if cv_title_col else None,
            skill_store, position_store,
        )
        for _, row in df_cv.iterrows()
    ])

    vac_graph = np.stack([
        compute_graph_vector(
            row[vac_skills_col], row[vac_title_col],
            skill_store, position_store,
        )
        for _, row in df_vac.iterrows()
    ])

    cv_text_n = np.stack([_l2(v) for v in cv_text_emb])
    vac_text_n = np.stack([_l2(v) for v in vac_text_emb])
    cv_graph_n = np.stack([_l2(v) for v in cv_graph])
    vac_graph_n = np.stack([_l2(v) for v in vac_graph])

    print(f"   CV: текст {cv_text_n.shape} + граф {cv_graph_n.shape}")
    print(f"   Vacancy: текст {vac_text_n.shape} + граф {vac_graph_n.shape}")

    return {
        'cv_text': cv_text_n, 'cv_graph': cv_graph_n,
        'vac_text': vac_text_n, 'vac_graph': vac_graph_n,
    }


if __name__ == "__main__":
    import pandas as pd
    from config import DataConfig
    from graph_embeddings import GraphEmbeddingStore

    dc = DataConfig()
    df_cv = pd.read_csv(dc.cv_csv)
    df_vac = pd.read_csv(dc.vac_csv)
    cv_text_emb = np.load(dc.cv_embeddings_npy)
    vac_text_emb = np.load(dc.vac_embeddings_npy)

    skill_store = GraphEmbeddingStore(64).load("skill_embeddings.npz")
    position_store = GraphEmbeddingStore(64).load("position_embeddings.npz")

    feats = build_hybrid_embeddings(
        df_cv, df_vac, cv_text_emb, vac_text_emb, skill_store, position_store,
        cv_title_col=dc.cv_title_col, vac_title_col=dc.vac_title_col,
    )

    for name, arr in feats.items():
        np.save(f"{name}_hybrid.npy", arr)