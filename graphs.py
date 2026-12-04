
"""
graphs.py
========================
Побудова двох графів, на яких базується вся гібридна частина роботи:

1. Skill Graph (неорієнтований, зважений)
   вершини = навички; ребро A-B = навички зустрічались в одному
   резюме/вакансії; вага = частота спільної появи.

2. Position Graph (орієнтований, зважений)
   вершини = посади; ребро A->B = зафіксований перехід "з посади A
   на посаду B"; вага = P(B наступна | A поточна) -- нормалізована
   ймовірність (сума вихідних ваг з кожної вершини = 1).

   Основний спосіб побудови -- з реальної хронології посад кандидата
   (build_position_graph). Якщо такої таблиці немає, є
   build_position_graph_fallback -- наближення через семантичну
   близькість посад суміжних рівнів (Junior->Mid->Senior). Це --
   евристика, яку слід явно занести в "Обмеження дослідження".
"""

import numpy as np
import networkx as nx
from collections import Counter
from itertools import combinations
from sklearn.metrics.pairwise import cosine_similarity

from data_processing import parse_skills, normalize_title
from config import GraphConfig, DataConfig


def build_skill_graph(df_cv, df_vac, cfg: GraphConfig, data_cfg: DataConfig) -> nx.Graph:
    print("Побудова Skill Graph...")

    cv_tokens = df_cv[data_cfg.cv_skills_col].fillna('').apply(parse_skills).tolist()
    vac_tokens = df_vac[data_cfg.vac_skills_col].fillna('').apply(parse_skills).tolist()

    freq = Counter()
    for tokens in cv_tokens + vac_tokens:
        freq.update(tokens)
    vocab = {w for w, _ in freq.most_common(cfg.top_n_skills)}

    G = nx.Graph()
    G.add_nodes_from(vocab)

    def add_pairs(token_lists):
        for tokens in token_lists:
            present = sorted(set(tokens) & vocab)
            for a, b in combinations(present, 2):
                if G.has_edge(a, b):
                    G[a][b]['weight'] += 1
                else:
                    G.add_edge(a, b, weight=1)

    add_pairs(cv_tokens)
    add_pairs(vac_tokens)

    n_full = G.number_of_edges()
    threshold = _skill_edge_threshold(G, cfg)
    weak = [(u, v) for u, v, d in G.edges(data=True) if d['weight'] < threshold]
    G.remove_edges_from(weak)
    G.remove_nodes_from(list(nx.isolates(G)))
    G.graph['edge_weight_threshold'] = threshold

    n = G.number_of_nodes()
    density = G.number_of_edges() / (n * (n - 1) / 2) if n > 1 else 0.0
    avg_degree = 2 * G.number_of_edges() / n if n else 0.0
    print(f"   Повний граф спільної появи: {n_full:,} ребер; поріг ваги = {threshold}")
    print(f"   Skill Graph: {n:,} вершин, {G.number_of_edges():,} ребер, "
          f"щільність {density * 100:.2f}%, середній ступінь {avg_degree:.1f}")
    return G


def _skill_edge_threshold(G: nx.Graph, cfg: GraphConfig) -> int:
    """Поріг ваги ребра: або фіксований, або такий, що дає цільову щільність графа."""
    if cfg.skill_graph_density is None or G.number_of_edges() == 0:
        return cfg.min_skill_edge_weight
    n = G.number_of_nodes()
    n_keep = max(1, int(cfg.skill_graph_density * n * (n - 1) / 2))
    weights = sorted((d['weight'] for _, _, d in G.edges(data=True)), reverse=True)
    return weights[min(n_keep, len(weights)) - 1]


def _normalize_transitions(G: nx.DiGraph) -> nx.DiGraph:
    for node in G.nodes():
        out_edges = list(G.out_edges(node, data=True))
        total = sum(d['weight'] for _, _, d in out_edges)
        if total > 0:
            for _, v, d in out_edges:
                d['prob'] = d['weight'] / total
    return G


def person_title_sequences(df_experience, person_col='person_id', title_col='title',
                           order_col='start_date', end_col='end_date'):
    """
    {person_id: [посада_1, посада_2, ...]} -- хронологія нормалізованих посад
    кожного кандидата з згорнутими послідовними повторами. Спільна для
    побудови графа і для оцінювання прогнозу наступної посади.
    """
    df = df_experience.copy()
    df[title_col] = df[title_col].map(normalize_title)
    df = df.dropna(subset=[person_col, title_col, order_col])
    # Дати у форматі ISO (YYYY-MM-DD) -> лексикографічне сортування = хронологічне;
    # за однакової дати початку раніше йде посада, що раніше завершилась
    sort_cols = [order_col] + ([end_col] if end_col in df.columns else [])

    sequences = {}
    for pid, group in df.groupby(person_col):
        titles = group.sort_values(sort_cols, kind='stable')[title_col].tolist()
        sequences[pid] = [t for i, t in enumerate(titles) if i == 0 or t != titles[i - 1]]
    return sequences


def build_position_graph(df_experience, cfg: GraphConfig,
                          person_col='person_id', title_col='title',
                          order_col='start_date', end_col='end_date') -> nx.DiGraph:
    """Реальний граф переходів -- з хронології посад кандидатів."""
    print("Побудова Position Graph з історії посад...")

    sequences = person_title_sequences(df_experience, person_col, title_col, order_col, end_col)
    counts = Counter()
    for titles in sequences.values():
        for a, b in zip(titles[:-1], titles[1:]):
            counts[(a, b)] += 1

    counts = {k: v for k, v in counts.items() if v >= cfg.min_transition_count}

    G = nx.DiGraph()
    for (a, b), w in counts.items():
        G.add_edge(a, b, weight=w)
    G = _normalize_transitions(G)

    print(f"   Position Graph: {G.number_of_nodes():,} вершин, {G.number_of_edges():,} переходів")
    return G


def build_position_graph_fallback(df_vac, vac_embeddings, cfg: GraphConfig,
                                   title_col='title', level_col='experience_level',
                                   top_k_similar=5) -> nx.DiGraph:
    """
    Наближена побудова графа переходів, якщо реальної історії посад немає.
    Для кожної Junior/Mid посади знаходить top-K семантично найближчих
    посад наступного рівня (за SBERT vac_embeddings) і трактує це як
    правдоподібний перехід. ЕВРИСТИКА -- задокументуйте це обмеження
    в тексті роботи.
    """
    print("УВАГА: fallback-побудова Position Graph (наближення через "
          "семантичну схожість посад, а не реальні дані про переходи).")

    df = df_vac.copy()
    df[title_col] = df[title_col].map(normalize_title)
    df = df.dropna(subset=[title_col])
    df[level_col] = df[level_col].astype(str).str.lower()

    level_rank = {'junior': 0, 'mid': 1, 'middle': 1, 'senior': 2}
    df['level_rank'] = df[level_col].map(level_rank)
    df = df.dropna(subset=['level_rank'])

    unique_df = df.drop_duplicates(subset=[title_col]).reset_index()
    title_to_idx = dict(zip(unique_df[title_col], unique_df['index']))

    counts = Counter()
    for _, row in unique_df.iterrows():
        src_title, src_level = row[title_col], row['level_rank']
        if src_level >= 2:
            continue
        candidates = unique_df[unique_df['level_rank'] == src_level + 1]
        if candidates.empty:
            continue

        src_vec = vac_embeddings[title_to_idx[src_title]].reshape(1, -1)
        cand_idx = [title_to_idx[t] for t in candidates[title_col]]
        sims = cosine_similarity(src_vec, vac_embeddings[cand_idx])[0]
        top = sims.argsort()[-top_k_similar:][::-1]

        for i in top:
            dst_title = candidates.iloc[i][title_col]
            counts[(src_title, dst_title)] += max(int(round(sims[i] * 10)), 1)

    counts = {k: v for k, v in counts.items() if v >= cfg.min_transition_count}

    G = nx.DiGraph()
    for (a, b), w in counts.items():
        G.add_edge(a, b, weight=w)
    G = _normalize_transitions(G)

    print(f"   Position Graph (fallback): {G.number_of_nodes():,} вершин, "
          f"{G.number_of_edges():,} переходів")
    return G


def build_graphs(bundle, graph_cfg: GraphConfig, data_cfg: DataConfig):
    """Зручна точка входу: будує обидва графи з готового DataBundle."""
    skill_graph = build_skill_graph(bundle.df_cv, bundle.df_vac, graph_cfg, data_cfg)

    if bundle.has_experience_history:
        position_graph = build_position_graph(bundle.df_experience, graph_cfg)
    else:
        position_graph = build_position_graph_fallback(
            bundle.df_vac, bundle.vac_embeddings, graph_cfg,
            title_col=data_cfg.vac_title_col, level_col=data_cfg.vac_level_col,
        )

    return skill_graph, position_graph


if __name__ == "__main__":
    from data_processing import load_data

    bundle = load_data(DataConfig())
    skill_graph, position_graph = build_graphs(bundle, GraphConfig(), DataConfig())

    import pickle
    with open("skill_graph.gpickle", "wb") as f:
        pickle.dump(skill_graph, f)
    with open("position_graph.gpickle", "wb") as f:
        pickle.dump(position_graph, f)