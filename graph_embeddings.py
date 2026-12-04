# """
# graph_embeddings.py
# ========================
# Навчання Node2Vec-представлень на Skill Graph та Position Graph.

# Node2Vec генерує на графі випадкові блукання фіксованої довжини й навчає
# на них Skip-gram (word2vec), тому структурно близькі вершини (навички,
# що часто зустрічаються разом; посади, між якими часто відбувається
# перехід) отримують близькі вектори -- на відміну від SBERT, який кодує
# ТЕКСТОВИЙ зміст, а не структурну роль у графі зв'язків.

# p (return parameter):   висока величина -> менша ймовірність повернення
# q (in-out parameter):   q<1 -> "вглиб" (послідовна структура),
#                          q>1 -> "вшир" (локальні спільноти)

# Для Position Graph свідомо обираємо q<1 -- нас цікавить саме послідовна
# кар'єрна структура, а не локальні кластери схожих посад.

# Встановлення: pip install node2vec gensim networkx --break-system-packages
# """

# import numpy as np
# import networkx as nx
# from node2vec import Node2Vec

# from config import GraphConfig


# class GraphEmbeddingStore:
#     """Тонка обгортка: словник {вершина: вектор} + save/load + fallback на нуль-вектор."""

#     def __init__(self, dimensions):
#         self.dimensions = dimensions
#         self.vectors = {}

#     def fit(self, graph: nx.Graph, walk_length, num_walks, p, q,
#             window=5, workers=4, seed=42):
#         if graph.number_of_nodes() == 0:
#             raise ValueError("Граф порожній")

#         print(f"   Node2Vec: {graph.number_of_nodes():,} вершин, "
#               f"dim={self.dimensions}, p={p}, q={q}")

#         n2v = Node2Vec(
#             graph, dimensions=self.dimensions, walk_length=walk_length,
#             num_walks=num_walks, p=p, q=q, workers=workers, seed=seed, quiet=True,
#         )
#         model = n2v.fit(window=window, min_count=1, batch_words=4)

#         self.vectors = {
#             node: model.wv[str(node)]
#             for node in graph.nodes() if str(node) in model.wv
#         }
#         print(f"   Готово: {len(self.vectors):,} векторів")
#         return self

#     def get(self, node):
#         if node in self.vectors:
#             return self.vectors[node]
#         return np.zeros(self.dimensions, dtype=np.float32)

#     def __contains__(self, node):
#         return node in self.vectors

#     def save(self, path):
#         nodes = np.array(list(self.vectors.keys()), dtype=object)
#         vecs = np.array(list(self.vectors.values()), dtype=np.float32)
#         np.savez(path, nodes=nodes, vectors=vecs)

#     def load(self, path):
#         data = np.load(path, allow_pickle=True)
#         self.vectors = {n: v for n, v in zip(data['nodes'], data['vectors'])}
#         self.dimensions = len(next(iter(self.vectors.values())))
#         return self


# def train_graph_embeddings(skill_graph, position_graph, cfg: GraphConfig):
#     print("Тренування графових ембедингів...")

#     skill_store = GraphEmbeddingStore(cfg.skill_embedding_dim).fit(
#         skill_graph, walk_length=cfg.node2vec_walk_length,
#         num_walks=cfg.node2vec_num_walks,
#         p=cfg.skill_graph_p, q=cfg.skill_graph_q,
#     )

#     position_store = GraphEmbeddingStore(cfg.position_embedding_dim).fit(
#         position_graph, walk_length=cfg.node2vec_walk_length,
#         num_walks=cfg.node2vec_num_walks,
#         p=cfg.position_graph_p, q=cfg.position_graph_q,
#     )

#     return skill_store, position_store


# if __name__ == "__main__":
#     import pickle

#     with open("skill_graph.gpickle", "rb") as f:
#         skill_graph = pickle.load(f)
#     with open("position_graph.gpickle", "rb") as f:
#         position_graph = pickle.load(f)

#     skill_store, position_store = train_graph_embeddings(
#         skill_graph, position_graph, GraphConfig()
#     )

#     skill_store.save("skill_embeddings.npz")
#     position_store.save("position_embeddings.npz")





"""
graph_embeddings.py
========================
Навчання Node2Vec-представлень на Skill Graph та Position Graph.

Node2Vec генерує на графі випадкові блукання фіксованої довжини й навчає
на них Skip-gram (word2vec), тому структурно близькі вершини (навички,
що часто зустрічаються разом; посади, між якими часто відбувається
перехід) отримують близькі вектори -- на відміну від SBERT, який кодує
ТЕКСТОВИЙ зміст, а не структурну роль у графі зв'язків.

p (return parameter):   висока величина -> менша ймовірність повернення
q (in-out parameter):   q<1 -> "вглиб" (послідовна структура),
                         q>1 -> "вшир" (локальні спільноти)

Для Position Graph свідомо обираємо q<1 -- нас цікавить саме послідовна
кар'єрна структура, а не локальні кластери схожих посад.

Встановлення: pip install node2vec gensim networkx --break-system-packages
"""

import numpy as np
import networkx as nx
from node2vec import Node2Vec

from config import GraphConfig


class GraphEmbeddingStore:
    """Тонка обгортка: словник {вершина: вектор} + save/load + fallback на нуль-вектор."""

    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.vectors = {}

    def fit(self, graph: nx.Graph, walk_length, num_walks, p, q,
            window=5, workers=4, seed=42):
        if graph.number_of_nodes() == 0:
            raise ValueError("Граф порожній")

        print(f"   Node2Vec: {graph.number_of_nodes():,} вершин, "
              f"dim={self.dimensions}, p={p}, q={q}")

        n2v = Node2Vec(
            graph, dimensions=self.dimensions, walk_length=walk_length,
            num_walks=num_walks, p=p, q=q, workers=workers, seed=seed, quiet=True,
        )
        # workers=1 і фіксований seed: багатопотоковий word2vec недетермінований
        model = n2v.fit(window=window, min_count=1, batch_words=4,
                        seed=seed, workers=1)

        self.vectors = {
            node: model.wv[str(node)]
            for node in graph.nodes() if str(node) in model.wv
        }
        print(f"   Готово: {len(self.vectors):,} векторів")
        return self

    def get(self, node):
        if node in self.vectors:
            return self.vectors[node]
        return np.zeros(self.dimensions, dtype=np.float32)

    def __contains__(self, node):
        return node in self.vectors

    def save(self, path):
        nodes = np.array(list(self.vectors.keys()), dtype=object)
        vecs = np.array(list(self.vectors.values()), dtype=np.float32)
        np.savez(path, nodes=nodes, vectors=vecs)

    def load(self, path):
        data = np.load(path, allow_pickle=True)
        self.vectors = {n: v for n, v in zip(data['nodes'], data['vectors'])}
        self.dimensions = len(next(iter(self.vectors.values())))
        return self


SKILL_EMB_PATH = "skill_embeddings.npz"
POSITION_EMB_PATH = "position_embeddings.npz"


def train_graph_embeddings(skill_graph, position_graph, cfg: GraphConfig, use_cache=True):
    """
    Якщо збережені вектори вже є -- завантажує їх, щоб кожен запуск
    використовував ті самі графові вектори. Щоб навчити Node2Vec заново,
    видаліть файли skill_embeddings.npz і position_embeddings.npz.
    """
    import os
    if use_cache and os.path.exists(SKILL_EMB_PATH) and os.path.exists(POSITION_EMB_PATH):
        print("Завантаження збережених графових ембедингів...")
        skill_store = GraphEmbeddingStore(cfg.skill_embedding_dim).load(SKILL_EMB_PATH)
        position_store = GraphEmbeddingStore(cfg.position_embedding_dim).load(POSITION_EMB_PATH)
        return skill_store, position_store

    print("Тренування графових ембедингів...")

    skill_store = GraphEmbeddingStore(cfg.skill_embedding_dim).fit(
        skill_graph, walk_length=cfg.node2vec_walk_length,
        num_walks=cfg.node2vec_num_walks,
        p=cfg.skill_graph_p, q=cfg.skill_graph_q,
    )

    position_store = GraphEmbeddingStore(cfg.position_embedding_dim).fit(
        position_graph, walk_length=cfg.node2vec_walk_length,
        num_walks=cfg.node2vec_num_walks,
        p=cfg.position_graph_p, q=cfg.position_graph_q,
    )

    if use_cache:
        skill_store.save(SKILL_EMB_PATH)
        position_store.save(POSITION_EMB_PATH)
    return skill_store, position_store


if __name__ == "__main__":
    import pickle

    with open("skill_graph.gpickle", "rb") as f:
        skill_graph = pickle.load(f)
    with open("position_graph.gpickle", "rb") as f:
        position_graph = pickle.load(f)

    skill_store, position_store = train_graph_embeddings(
        skill_graph, position_graph, GraphConfig()
    )

    skill_store.save("skill_embeddings.npz")
    position_store.save("position_embeddings.npz")