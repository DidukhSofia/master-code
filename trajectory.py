
# """
# trajectory.py
# ========================
# Заміна наївного "топ-5 по кожному рівню" на пошук РЕАЛЬНОГО шляху
# в Position Graph.

# Математична ідея:
#     Position Graph -- орієнтований граф, де ребро A->B має вагу
#     prob = P(наступна посада = B | поточна = A).

#     Найімовірніший шлях від A до цільової посади Z максимізує добуток
#     ймовірностей уздовж шляху:
#         P(шлях) = П_i P(v_i -> v_{i+1})

#     Максимізація добутку <=> мінімізація суми від'ємних логарифмів:
#         cost(u, v) = -log(P(u -> v))
#         argmin_шлях  Σ cost(v_i, v_{i+1})   <=>   argmax_шлях  P(шлях)

#     Це зводить задачу до класичного найкоротшого шляху -> алгоритм Дейкстри.
# """

# import numpy as np
# import networkx as nx
# from sklearn.metrics.pairwise import cosine_similarity

# from data_processing import normalize_title


# class TrajectoryEngine:

#     def __init__(self, position_graph: nx.DiGraph, position_store=None):
#         self.graph = position_graph
#         self.position_store = position_store
#         self.cost_graph = self._to_cost_graph(position_graph)

#     @staticmethod
#     def _to_cost_graph(G):
#         cost_G = nx.DiGraph()
#         for u, v, d in G.edges(data=True):
#             p = max(d.get('prob', 1e-6), 1e-6)
#             cost_G.add_edge(u, v, cost=-np.log(p), prob=p)
#         return cost_G

#     def _resolve_node(self, title):
#         """Точна назва посади -> найближча відома вершина графа (за графовим ембедингом)."""
#         title = normalize_title(title)
#         if title is None:
#             return None
#         if title in self.graph.nodes:
#             return title
#         if self.position_store is not None and title in self.position_store:
#             target_vec = self.position_store.get(title).reshape(1, -1)
#             candidates = [n for n in self.graph.nodes() if n in self.position_store]
#             if not candidates:
#                 return None
#             cand_vecs = np.stack([self.position_store.get(n) for n in candidates])
#             sims = cosine_similarity(target_vec, cand_vecs)[0]
#             return candidates[int(sims.argmax())]
#         return None

#     def find_path(self, source_title, target_title):
#         source = self._resolve_node(source_title)
#         target = self._resolve_node(target_title)

#         if source is None or target is None:
#             return {'found': False, 'reason': 'posada_not_in_graph',
#                     'path': [], 'path_probability': 0.0, 'steps': []}

#         try:
#             node_path = nx.dijkstra_path(self.cost_graph, source, target, weight='cost')
#         except nx.NetworkXNoPath:
#             return {'found': False, 'reason': 'no_path',
#                     'path': [], 'path_probability': 0.0, 'steps': []}

#         steps, path_prob = [], 1.0
#         for a, b in zip(node_path[:-1], node_path[1:]):
#             p = self.cost_graph[a][b]['prob']
#             path_prob *= p
#             steps.append({'from': a, 'to': b, 'probability': round(p, 4)})

#         return {'found': True, 'path': node_path,
#                 'path_probability': round(path_prob, 6), 'steps': steps}

#     def next_steps(self, source_title, top_k=10):
#         """Топ-K найімовірніших наступних посад: вихідні ребра за спаданням P(b|a)."""
#         source = self._resolve_node(source_title)
#         if source is None:
#             return []
#         out = sorted(self.graph.out_edges(source, data=True),
#                      key=lambda e: e[2].get('prob', 0.0), reverse=True)
#         return [v for _, v, _ in out[:top_k]]

#     def suggest_targets(self, source_title, min_hops=1, max_hops=4, top_k=5):
#         """Топ-K реалістичних наступних кроків замість фіксованого рівня Senior."""
#         source = self._resolve_node(source_title)
#         if source is None or source not in self.cost_graph:
#             return []

#         # Один BFS (з обмеженням глибини) і один прохід Дейкстри від джерела
#         # дають кількість кроків і найімовірніші шляхи до ВСІХ вершин одразу,
#         # замість окремого пошуку для кожної цільової посади.
#         hops_map = nx.single_source_shortest_path_length(self.graph, source, cutoff=max_hops)
#         dist, paths = nx.single_source_dijkstra(self.cost_graph, source, weight='cost')

#         candidates = []
#         for target, hops in hops_map.items():
#             if target == source or not (min_hops <= hops <= max_hops) or target not in paths:
#                 continue
#             candidates.append({
#                 'target': target, 'hops': hops,
#                 'path': paths[target],
#                 'path_probability': round(float(np.exp(-dist[target])), 6),
#             })

#         candidates.sort(key=lambda r: r['path_probability'], reverse=True)
#         return candidates[:top_k]

#     def build_trajectory(self, source_title, target_title=None, skills_gap_fn=None):
#         """
#         Якщо target_title не заданий -- повертає до 5 найімовірніших траєкторій
#         (за suggest_targets). Якщо skills_gap_fn(step_title) переданий,
#         для кожного кроку шляху додається аналіз розриву навичок,
#         що дає кандидату конкретний план навчання на кожному етапі.
#         """
#         if target_title:
#             candidates = [{'target': normalize_title(target_title)}]
#         else:
#             candidates = self.suggest_targets(source_title)

#         trajectories = []
#         for c in candidates:
#             result = self.find_path(source_title, c['target'])
#             if not result['found']:
#                 continue
#             if skills_gap_fn:
#                 for step in result['steps']:
#                     step['skills_gap'] = skills_gap_fn(step['to'])
#             trajectories.append(result)
#         return trajectories



"""
trajectory.py
========================
Заміна наївного "топ-5 по кожному рівню" на пошук РЕАЛЬНОГО шляху
в Position Graph.

Математична ідея:
    Position Graph -- орієнтований граф, де ребро A->B має вагу
    prob = P(наступна посада = B | поточна = A).

    Найімовірніший шлях від A до цільової посади Z максимізує добуток
    ймовірностей уздовж шляху:
        P(шлях) = П_i P(v_i -> v_{i+1})

    Максимізація добутку <=> мінімізація суми від'ємних логарифмів:
        cost(u, v) = -log(P(u -> v))
        argmin_шлях  Σ cost(v_i, v_{i+1})   <=>   argmax_шлях  P(шлях)

    Це зводить задачу до класичного найкоротшого шляху -> алгоритм Дейкстри.
"""

import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

from data_processing import normalize_title


class TrajectoryEngine:

    def __init__(self, position_graph: nx.DiGraph, position_store=None):
        self.graph = position_graph
        self.position_store = position_store
        self.cost_graph = self._to_cost_graph(position_graph)

    @staticmethod
    def _to_cost_graph(G):
        cost_G = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            p = max(d.get('prob', 1e-6), 1e-6)
            cost_G.add_edge(u, v, cost=-np.log(p), prob=p)
        return cost_G

    def _resolve_node(self, title):
        """Точна назва посади -> найближча відома вершина графа (за графовим ембедингом)."""
        title = normalize_title(title)
        if title is None:
            return None
        if title in self.graph.nodes:
            return title
        if self.position_store is not None and title in self.position_store:
            target_vec = self.position_store.get(title).reshape(1, -1)
            candidates = [n for n in self.graph.nodes() if n in self.position_store]
            if not candidates:
                return None
            cand_vecs = np.stack([self.position_store.get(n) for n in candidates])
            sims = cosine_similarity(target_vec, cand_vecs)[0]
            return candidates[int(sims.argmax())]
        return None

    def find_path(self, source_title, target_title):
        source = self._resolve_node(source_title)
        target = self._resolve_node(target_title)

        if source is None or target is None:
            return {'found': False, 'reason': 'posada_not_in_graph',
                    'path': [], 'path_probability': 0.0, 'steps': []}

        try:
            node_path = nx.dijkstra_path(self.cost_graph, source, target, weight='cost')
        except nx.NetworkXNoPath:
            return {'found': False, 'reason': 'no_path',
                    'path': [], 'path_probability': 0.0, 'steps': []}

        steps, path_prob = [], 1.0
        for a, b in zip(node_path[:-1], node_path[1:]):
            p = self.cost_graph[a][b]['prob']
            path_prob *= p
            steps.append({'from': a, 'to': b, 'probability': round(p, 4)})

        return {'found': True, 'path': node_path,
                'path_probability': round(path_prob, 6), 'steps': steps}

    def _path_result(self, node_path):
        steps, path_prob = [], 1.0
        for a, b in zip(node_path[:-1], node_path[1:]):
            p = self.cost_graph[a][b]['prob']
            path_prob *= p
            steps.append({'from': a, 'to': b, 'probability': round(p, 4)})
        return {'found': True, 'path': node_path,
                'path_probability': round(path_prob, 6), 'steps': steps}

    def next_steps(self, source_title, top_k=10):
        """Топ-K найімовірніших наступних посад: вихідні ребра за спаданням P(b|a)."""
        source = self._resolve_node(source_title)
        if source is None:
            return []
        out = sorted(self.graph.out_edges(source, data=True),
                     key=lambda e: e[2].get('prob', 0.0), reverse=True)
        return [v for _, v, _ in out[:top_k]]

    @staticmethod
    def _reliable_subgraph(G, source, min_out):
        """Залишає ребра лише з тих посад, з яких є >= min_out переходів (джерело -- завжди)."""
        keep = nx.DiGraph()
        for u in G.nodes():
            out = list(G.out_edges(u, data=True))
            total = sum(d.get('weight', 1) for _, _, d in out)
            if u == source or total >= min_out:
                for a, b, d in out:
                    keep.add_edge(a, b, **d)
        return keep

    def suggest_targets(self, source_title, min_hops=1, max_hops=4, top_k=5, per_hop=None,
                        min_out=20):
        """
        Топ-K реалістичних цільових посад.
        Якщо per_hop не заданий -- загальний топ-K за ймовірністю шляху
        (тоді переважають прямі переходи, бо кожен крок зменшує добуток).
        Якщо per_hop = m -- окремо по m найімовірніших цілей для кожної
        кількості кроків (1, 2, ..., max_hops), щоб показати і довші шляхи.
        Для довших шляхів використовуються лише посади, з яких у даних
        є щонайменше min_out переходів: інакше рідкісна посада з одним
        спостереженням дає P = 1 і "випадкові" ланцюжки.
        """
        source = self._resolve_node(source_title)
        if source is None or source not in self.cost_graph:
            return []

        # Один BFS (з обмеженням глибини) і один прохід Дейкстри від джерела
        # дають кількість кроків і найімовірніші шляхи до ВСІХ вершин одразу,
        # замість окремого пошуку для кожної цільової посади.
        graph, cost_graph = self.graph, self.cost_graph
        if per_hop is not None:
            graph = self._reliable_subgraph(self.graph, source, min_out)
            cost_graph = self._to_cost_graph(graph)
            if source not in cost_graph:
                return []
        hops_map = nx.single_source_shortest_path_length(graph, source, cutoff=max_hops)
        dist, paths = nx.single_source_dijkstra(cost_graph, source, weight='cost')

        candidates = []
        for target, hops in hops_map.items():
            if target == source or not (min_hops <= hops <= max_hops) or target not in paths:
                continue
            candidates.append({
                'target': target, 'hops': hops,
                'path': paths[target],
                'path_probability': round(float(np.exp(-dist[target])), 6),
            })

        candidates.sort(key=lambda r: r['path_probability'], reverse=True)
        if per_hop is None:
            return candidates[:top_k]

        result = []
        for h in range(min_hops, max_hops + 1):
            same_len = [c for c in candidates
                        if c['hops'] == h and len(c['path']) - 1 == h]
            result.extend(same_len[:per_hop])
        return result

    def build_trajectory(self, source_title, target_title=None, skills_gap_fn=None,
                         per_hop=None, max_hops=4):
        """
        Якщо target_title не заданий -- повертає до 5 найімовірніших траєкторій
        (за suggest_targets). Якщо skills_gap_fn(step_title) переданий,
        для кожного кроку шляху додається аналіз розриву навичок,
        що дає кандидату конкретний план навчання на кожному етапі.
        """
        if target_title:
            candidates = [{'target': normalize_title(target_title)}]
        else:
            candidates = self.suggest_targets(source_title, max_hops=max_hops, per_hop=per_hop)

        trajectories = []
        for c in candidates:
            if per_hop is not None and 'path' in c:
                result = self._path_result(c['path'])
            else:
                result = self.find_path(source_title, c['target'])
            if not result['found']:
                continue
            if skills_gap_fn:
                for step in result['steps']:
                    step['skills_gap'] = skills_gap_fn(step['to'])
            trajectories.append(result)
        return trajectories