
# """
# evaluation.py
# ========================
# Оцінка якості системи на двох рівнях.

# 1. Ранжування вакансій (HitRate@K, MRR@K, Diversity@K).
#    Еталон релевантності будується за ПЕРЕТИНОМ НАВИЧОК кандидата і
#    вакансії (коефіцієнт Отіаї), а не за SBERT-схожістю. Причина: моделі
#    навчаються на мітках зі SBERT, а baseline ранжує тим самим SBERT --
#    еталон з того ж джерела робив би baseline тривіально ідеальним
#    (HitRate = 1, MRR = 1/4) і карав би будь-яку модель, що відходить від
#    SBERT. Еталон за навичками є незалежним критерієм для всіх трьох підходів.

# 2. Прогноз наступної посади на відкладеній вибірці.
#    Частина кандидатів НЕ використовується для побудови графа переходів.
#    Для кожного з них останній перехід (t_{n-1} -> t_n) є тестовим
#    прикладом: метод отримує t_{n-1} і повинен передбачити t_n.
#    Порівнюються три методи з однаковою множиною кандидатних посад:
#        Popularity      -- найпоширеніші цільові посади (нижня межа)
#        Text (SBERT)    -- семантично найближчі назви посад (text-only підхід)
#        Graph (Markov)  -- найімовірніші переходи у графі посад
#    Метрики:
#        HitRate@K       -- фактична наступна посада є серед K передбачених
#        MRR@K
#        TP@1            -- передбачений перехід зустрічається серед
#                           відкладених реальних переходів (Trajectory Plausibility)
# """

# import numpy as np
# from scipy.sparse import csr_matrix
# from sklearn.metrics.pairwise import cosine_similarity

# from config import EvalConfig
# from data_processing import parse_skills


# # ──────────────────────────────────────────────────────────────────────
# # 1. Ранжування вакансій
# # ──────────────────────────────────────────────────────────────────────
# def build_skill_ground_truth(df_cv, df_vac, test_cv_indices, cfg: EvalConfig,
#                              cv_skills_col='skills', vac_skills_col='text_features'):
#     """
#     Для кожного тестового кандидата c -- множина з gt_top_n вакансій з
#     найбільшим коефіцієнтом Отіаї (косинус бінарних векторів навичок):
#         O(c, v) = |S_c ∩ S_v| / sqrt(|S_c| · |S_v|)
#     з умовою |S_c ∩ S_v| >= gt_min_overlap. Кандидати без жодної такої
#     вакансії не оцінюються.
#     """
#     vocab, rows, cols = {}, [], []
#     for i, toks in enumerate(df_vac[vac_skills_col].map(parse_skills)):
#         for t in toks:
#             rows.append(i)
#             cols.append(vocab.setdefault(t, len(vocab)))
#     V = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
#                    shape=(len(df_vac), len(vocab)))
#     vac_sizes = np.asarray(V.sum(axis=1)).ravel()

#     ground_truth = {}
#     for cv_idx in test_cv_indices:
#         cv_tokens = parse_skills(df_cv.iloc[cv_idx][cv_skills_col])
#         known = [vocab[t] for t in cv_tokens if t in vocab]
#         if not known:
#             continue
#         c = np.zeros(len(vocab), dtype=np.float32)
#         c[known] = 1.0
#         overlap = V @ c
#         score = overlap / np.sqrt(vac_sizes * len(cv_tokens) + 1e-9)
#         score[overlap < cfg.gt_min_overlap] = 0.0

#         top = np.argsort(-score, kind='stable')[:cfg.gt_top_n]
#         top = top[score[top] > 0]
#         if len(top):
#             ground_truth[int(cv_idx)] = set(top.tolist())

#     sizes = [len(g) for g in ground_truth.values()]
#     print(f"   Еталон за навичками: {len(ground_truth)} з {len(test_cv_indices)} кандидатів "
#           f"мають релевантні вакансії (середній розмір еталону {np.mean(sizes):.1f})")
#     return ground_truth


# def evaluate_ranking(cv_repr, vac_repr, ground_truth, vac_text_emb, cfg: EvalConfig):
#     """
#     cv_repr / vac_repr -- вектори з будь-якої моделі (SBERT для baseline
#                           або вихід веж); ранжування за скалярним добутком.
#     ground_truth       -- {cv_idx: множина релевантних вакансій}
#     vac_text_emb       -- SBERT-вектори вакансій для Diversity (спільний
#                           простір для всіх моделей).
#     """
#     results = {k: {'hit': [], 'mrr': [], 'div': []} for k in cfg.k_values}

#     for cv_idx, gt in ground_truth.items():
#         scores = vac_repr @ cv_repr[cv_idx]
#         order = np.argsort(-scores, kind='stable')

#         for k in cfg.k_values:
#             top_k = order[:k]
#             ranks = [r for r, idx in enumerate(top_k, 1) if idx in gt]
#             results[k]['hit'].append(int(bool(ranks)))
#             results[k]['mrr'].append(1.0 / ranks[0] if ranks else 0.0)

#             sim_m = cosine_similarity(vac_text_emb[top_k])
#             np.fill_diagonal(sim_m, 0)
#             results[k]['div'].append(1 - sim_m.sum() / (k * (k - 1)))

#     return {
#         k: {
#             'HitRate': float(np.mean(results[k]['hit'])),
#             'MRR': float(np.mean(results[k]['mrr'])),
#             'Diversity': float(np.mean(results[k]['div'])),
#         }
#         for k in cfg.k_values
#     }


# def print_comparison(baseline, text_only, hybrid, k_values, n_evaluated):
#     print("\n" + "=" * 92)
#     print("РАНЖУВАННЯ ВАКАНСІЙ  (еталон -- перетин навичок, "
#           f"оцінено кандидатів: {n_evaluated})")
#     print("Baseline (SBERT cosine)  vs  Text-only Two-Tower  vs  Hybrid Two-Tower")
#     print("=" * 92)
#     for k in k_values:
#         print(f"\n  K = {k}")
#         print(f"  {'Метрика':<11}{'Baseline':>10}{'Text-only':>11}{'Hybrid':>10}"
#               f"{'Δ, п.п.':>11}{'Δ, відн.':>11}")
#         for metric in ['HitRate', 'MRR', 'Diversity']:
#             b, t, h = baseline[k][metric], text_only[k][metric], hybrid[k][metric]
#             rel = f"{(h - t) / t * 100:+.1f}%" if t > 0 else "—"
#             print(f"  {metric:<11}{b:>10.4f}{t:>11.4f}{h:>10.4f}"
#                   f"{(h - t) * 100:>+11.2f}{rel:>11}")
#     print("\n  Δ -- різниця Hybrid відносно Text-only: у процентних пунктах і відносна.")


# # ──────────────────────────────────────────────────────────────────────
# # 2. Прогноз наступної посади
# # ──────────────────────────────────────────────────────────────────────
# def split_persons(df_experience, holdout_share, seed, person_col='person_id'):
#     """Розбиття історії посад за КАНДИДАТАМИ: відкладені не потрапляють у граф."""
#     persons = df_experience[person_col].unique()
#     rng = np.random.default_rng(seed)
#     held = set(rng.choice(persons, int(len(persons) * holdout_share), replace=False).tolist())
#     mask = df_experience[person_col].isin(held)
#     print(f"Відкладено для оцінки траєкторій: {len(held):,} кандидатів "
#           f"({mask.sum():,} записів посад)")
#     return (df_experience[~mask].reset_index(drop=True),
#             df_experience[mask].reset_index(drop=True))


# def evaluate_next_step_prediction(test_sequences, trajectory_engine, k_values,
#                                   text_encoder=None, batch_size=512):
#     """
#     test_sequences    -- {person_id: [посади]} відкладених кандидатів
#     trajectory_engine -- TrajectoryEngine, побудований БЕЗ цих кандидатів
#     text_encoder      -- функція list[str] -> L2-нормалізовані вектори (SBERT);
#                          якщо None, текстовий метод пропускається
#     """
#     graph = trajectory_engine.graph
#     nodes = list(graph.nodes())
#     node_idx = {n: i for i, n in enumerate(nodes)}
#     max_k = max(k_values)

#     test_edges, cases, n_total = set(), [], 0
#     for titles in test_sequences.values():
#         if len(titles) < 2:
#             continue
#         n_total += 1
#         test_edges.update(zip(titles[:-1], titles[1:]))
#         src, truth = titles[-2], titles[-1]
#         if src in node_idx:          # однакова підмножина для всіх методів
#             cases.append((src, truth))

#     if not cases:
#         print("   Немає тестових переходів з відомою вихідною посадою")
#         return {}

#     n_truth_known = sum(truth in node_idx for _, truth in cases)
#     print(f"   Тестових кандидатів з >=2 посадами: {n_total:,}; вихідна посада є в графі: "
#           f"{len(cases):,}; фактична наступна посада є в графі: {n_truth_known:,}")

#     sources = sorted({s for s, _ in cases})
#     predictions = {}

#     # Popularity: посади з найбільшою кількістю вхідних переходів
#     in_weight = np.zeros(len(nodes))
#     for _, v, d in graph.edges(data=True):
#         in_weight[node_idx[v]] += d.get('weight', 1)
#     popular = [nodes[i] for i in np.argsort(-in_weight, kind='stable')[:max_k + 1]]
#     predictions['Popularity'] = {s: [t for t in popular if t != s][:max_k] for s in sources}

#     # Text (SBERT): семантично найближчі назви посад
#     if text_encoder is not None:
#         node_emb = text_encoder(nodes)
#         src_emb = text_encoder(sources)
#         text_pred = {}
#         for start in range(0, len(sources), batch_size):
#             sims = src_emb[start:start + batch_size] @ node_emb.T
#             for j, s in enumerate(sources[start:start + batch_size]):
#                 sims[j, node_idx[s]] = -np.inf
#                 top = np.argpartition(-sims[j], max_k)[:max_k]
#                 top = top[np.argsort(-sims[j][top])]
#                 text_pred[s] = [nodes[i] for i in top]
#         predictions['Text (SBERT)'] = text_pred

#     # Graph (Markov): найімовірніші переходи з поточної посади
#     predictions['Graph (Markov)'] = {s: trajectory_engine.next_steps(s, max_k) for s in sources}

#     results = {}
#     for method, pred in predictions.items():
#         hits = {k: 0 for k in k_values}
#         mrr, plausible = 0.0, 0
#         for src, truth in cases:
#             ranked = pred[src]
#             if truth in ranked[:max_k]:
#                 rank = ranked.index(truth) + 1
#                 mrr += 1.0 / rank
#                 for k in k_values:
#                     hits[k] += int(rank <= k)
#             if ranked and (src, ranked[0]) in test_edges:
#                 plausible += 1
#         n = len(cases)
#         results[method] = {
#             **{f'HitRate@{k}': hits[k] / n for k in k_values},
#             f'MRR@{max_k}': mrr / n,
#             'TP@1': plausible / n,
#         }
#     results['_n_cases'] = len(cases)
#     return results


# def print_trajectory_results(results):
#     if not results:
#         return
#     n = results.pop('_n_cases')
#     methods = list(results)
#     metrics = list(results[methods[0]])
#     print("\n" + "=" * 92)
#     print(f"ПРОГНОЗ НАСТУПНОЇ ПОСАДИ  (відкладена вибірка, тестових переходів: {n:,})")
#     print("=" * 92)
#     print(f"  {'Метрика':<12}" + "".join(f"{m:>18}" for m in methods))
#     for metric in metrics:
#         print(f"  {metric:<12}" + "".join(f"{results[m][metric]:>18.4f}" for m in methods))
#     print("\n  HitRate@K -- фактична наступна посада серед K передбачених;")
#     print("  TP@1 -- передбачений перехід трапляється серед відкладених реальних переходів.")


"""
evaluation.py
========================
Оцінка якості системи на двох рівнях.

1. Ранжування вакансій (HitRate@K, MRR@K, Diversity@K).
   Еталон релевантності будується за ПЕРЕТИНОМ НАВИЧОК кандидата і
   вакансії (коефіцієнт Отіаї), а не за SBERT-схожістю. Причина: моделі
   навчаються на мітках зі SBERT, а baseline ранжує тим самим SBERT --
   еталон з того ж джерела робив би baseline тривіально ідеальним
   (HitRate = 1, MRR = 1/4) і карав би будь-яку модель, що відходить від
   SBERT. Еталон за навичками є незалежним критерієм для всіх трьох підходів.

2. Прогноз наступної посади на відкладеній вибірці.
   Частина кандидатів НЕ використовується для побудови графа переходів.
   Для кожного з них останній перехід (t_{n-1} -> t_n) є тестовим
   прикладом: метод отримує t_{n-1} і повинен передбачити t_n.
   Порівнюються три методи з однаковою множиною кандидатних посад:
       Popularity      -- найпоширеніші цільові посади (нижня межа)
       Text (SBERT)    -- семантично найближчі назви посад (text-only підхід)
       Graph (переходи) -- найімовірніші переходи у графі посад
   Метрики:
       HitRate@K       -- фактична наступна посада є серед K передбачених
       MRR@K
       TP@1            -- передбачений перехід зустрічається серед
                          відкладених реальних переходів (Trajectory Plausibility)
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from config import EvalConfig
from data_processing import parse_skills


# ──────────────────────────────────────────────────────────────────────
# 1. Ранжування вакансій
# ──────────────────────────────────────────────────────────────────────
def build_skill_ground_truth(df_cv, df_vac, test_cv_indices, cfg: EvalConfig,
                             cv_skills_col='skills', vac_skills_col='text_features'):
    """
    Для кожного тестового кандидата c -- множина з gt_top_n вакансій з
    найбільшим коефіцієнтом Отіаї (косинус бінарних векторів навичок):
        O(c, v) = |S_c ∩ S_v| / sqrt(|S_c| · |S_v|)
    з умовою |S_c ∩ S_v| >= gt_min_overlap. Кандидати без жодної такої
    вакансії не оцінюються.
    """
    vocab, rows, cols = {}, [], []
    for i, toks in enumerate(df_vac[vac_skills_col].map(parse_skills)):
        for t in toks:
            rows.append(i)
            cols.append(vocab.setdefault(t, len(vocab)))
    V = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                   shape=(len(df_vac), len(vocab)))
    vac_sizes = np.asarray(V.sum(axis=1)).ravel()

    ground_truth = {}
    for cv_idx in test_cv_indices:
        cv_tokens = parse_skills(df_cv.iloc[cv_idx][cv_skills_col])
        known = [vocab[t] for t in cv_tokens if t in vocab]
        if not known:
            continue
        c = np.zeros(len(vocab), dtype=np.float32)
        c[known] = 1.0
        overlap = V @ c
        score = overlap / np.sqrt(vac_sizes * len(cv_tokens) + 1e-9)
        score[overlap < cfg.gt_min_overlap] = 0.0

        top = np.argsort(-score, kind='stable')[:cfg.gt_top_n]
        top = top[score[top] > 0]
        if len(top):
            ground_truth[int(cv_idx)] = set(top.tolist())

    sizes = [len(g) for g in ground_truth.values()]
    print(f"   Еталон за навичками: {len(ground_truth)} з {len(test_cv_indices)} кандидатів "
          f"мають релевантні вакансії (середній розмір еталону {np.mean(sizes):.1f})")
    return ground_truth


def evaluate_ranking(cv_repr, vac_repr, ground_truth, vac_text_emb, cfg: EvalConfig):
    """
    cv_repr / vac_repr -- вектори з будь-якої моделі (SBERT для baseline
                          або вихід веж); ранжування за скалярним добутком.
    ground_truth       -- {cv_idx: множина релевантних вакансій}
    vac_text_emb       -- SBERT-вектори вакансій для Diversity (спільний
                          простір для всіх моделей).
    """
    results = {k: {'hit': [], 'mrr': [], 'div': []} for k in cfg.k_values}

    for cv_idx, gt in ground_truth.items():
        scores = vac_repr @ cv_repr[cv_idx]
        order = np.argsort(-scores, kind='stable')

        for k in cfg.k_values:
            top_k = order[:k]
            ranks = [r for r, idx in enumerate(top_k, 1) if idx in gt]
            results[k]['hit'].append(int(bool(ranks)))
            results[k]['mrr'].append(1.0 / ranks[0] if ranks else 0.0)

            sim_m = cosine_similarity(vac_text_emb[top_k])
            np.fill_diagonal(sim_m, 0)
            results[k]['div'].append(1 - sim_m.sum() / (k * (k - 1)))

    return {
        k: {
            'HitRate': float(np.mean(results[k]['hit'])),
            'MRR': float(np.mean(results[k]['mrr'])),
            'Diversity': float(np.mean(results[k]['div'])),
        }
        for k in cfg.k_values
    }


def print_comparison(baseline, text_only, hybrid, k_values, n_evaluated):
    print("\n" + "=" * 92)
    print("РАНЖУВАННЯ ВАКАНСІЙ  (еталон -- перетин навичок, "
          f"оцінено кандидатів: {n_evaluated})")
    print("Baseline (SBERT cosine)  vs  Text-only Two-Tower  vs  Hybrid Two-Tower")
    print("=" * 92)
    for k in k_values:
        print(f"\n  K = {k}")
        print(f"  {'Метрика':<11}{'Baseline':>10}{'Text-only':>11}{'Hybrid':>10}"
              f"{'Δ, п.п.':>11}{'Δ, відн.':>11}")
        for metric in ['HitRate', 'MRR', 'Diversity']:
            b, t, h = baseline[k][metric], text_only[k][metric], hybrid[k][metric]
            rel = f"{(h - t) / t * 100:+.1f}%" if t > 0 else "—"
            print(f"  {metric:<11}{b:>10.4f}{t:>11.4f}{h:>10.4f}"
                  f"{(h - t) * 100:>+11.2f}{rel:>11}")
    print("\n  Δ -- різниця Hybrid відносно Text-only: у процентних пунктах і відносна.")


# ──────────────────────────────────────────────────────────────────────
# 2. Прогноз наступної посади
# ──────────────────────────────────────────────────────────────────────
def split_persons(df_experience, holdout_share, seed, person_col='person_id'):
    """Розбиття історії посад за КАНДИДАТАМИ: відкладені не потрапляють у граф."""
    persons = df_experience[person_col].unique()
    rng = np.random.default_rng(seed)
    held = set(rng.choice(persons, int(len(persons) * holdout_share), replace=False).tolist())
    mask = df_experience[person_col].isin(held)
    print(f"Відкладено для оцінки траєкторій: {len(held):,} кандидатів "
          f"({mask.sum():,} записів посад)")
    return (df_experience[~mask].reset_index(drop=True),
            df_experience[mask].reset_index(drop=True))


def evaluate_next_step_prediction(test_sequences, trajectory_engine, k_values,
                                  text_encoder=None, batch_size=512):
    """
    test_sequences    -- {person_id: [посади]} відкладених кандидатів
    trajectory_engine -- TrajectoryEngine, побудований БЕЗ цих кандидатів
    text_encoder      -- функція list[str] -> L2-нормалізовані вектори (SBERT);
                         якщо None, текстовий метод пропускається
    """
    graph = trajectory_engine.graph
    nodes = list(graph.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    max_k = max(k_values)

    test_edges, cases, n_total = set(), [], 0
    for titles in test_sequences.values():
        if len(titles) < 2:
            continue
        n_total += 1
        test_edges.update(zip(titles[:-1], titles[1:]))
        src, truth = titles[-2], titles[-1]
        if src in node_idx:          # однакова підмножина для всіх методів
            cases.append((src, truth))

    if not cases:
        print("   Немає тестових переходів з відомою вихідною посадою")
        return {}

    n_truth_known = sum(truth in node_idx for _, truth in cases)
    print(f"   Тестових кандидатів з >=2 посадами: {n_total:,}; вихідна посада є в графі: "
          f"{len(cases):,}; фактична наступна посада є в графі: {n_truth_known:,}")

    sources = sorted({s for s, _ in cases})
    predictions = {}

    # Popularity: посади з найбільшою кількістю вхідних переходів
    in_weight = np.zeros(len(nodes))
    for _, v, d in graph.edges(data=True):
        in_weight[node_idx[v]] += d.get('weight', 1)
    popular = [nodes[i] for i in np.argsort(-in_weight, kind='stable')[:max_k + 1]]
    predictions['Popularity'] = {s: [t for t in popular if t != s][:max_k] for s in sources}

    # Text (SBERT): семантично найближчі назви посад
    if text_encoder is not None:
        node_emb = text_encoder(nodes)
        src_emb = text_encoder(sources)
        text_pred = {}
        for start in range(0, len(sources), batch_size):
            sims = src_emb[start:start + batch_size] @ node_emb.T
            for j, s in enumerate(sources[start:start + batch_size]):
                sims[j, node_idx[s]] = -np.inf
                top = np.argpartition(-sims[j], max_k)[:max_k]
                top = top[np.argsort(-sims[j][top])]
                text_pred[s] = [nodes[i] for i in top]
        predictions['Text (SBERT)'] = text_pred

    # Graph (переходи): найімовірніші переходи з поточної посади
    predictions['Graph (переходи)'] = {s: trajectory_engine.next_steps(s, max_k) for s in sources}

    results = {}
    for method, pred in predictions.items():
        hits = {k: 0 for k in k_values}
        mrr, plausible = 0.0, 0
        for src, truth in cases:
            ranked = pred[src]
            if truth in ranked[:max_k]:
                rank = ranked.index(truth) + 1
                mrr += 1.0 / rank
                for k in k_values:
                    hits[k] += int(rank <= k)
            if ranked and (src, ranked[0]) in test_edges:
                plausible += 1
        n = len(cases)
        results[method] = {
            **{f'HitRate@{k}': hits[k] / n for k in k_values},
            f'MRR@{max_k}': mrr / n,
            'TP@1': plausible / n,
        }
    results['_n_cases'] = len(cases)
    return results


def print_trajectory_results(results):
    if not results:
        return
    n = results.pop('_n_cases')
    methods = list(results)
    metrics = list(results[methods[0]])
    print("\n" + "=" * 92)
    print(f"ПРОГНОЗ НАСТУПНОЇ ПОСАДИ  (відкладена вибірка, тестових переходів: {n:,})")
    print("=" * 92)
    print(f"  {'Метрика':<12}" + "".join(f"{m:>18}" for m in methods))
    for metric in metrics:
        print(f"  {metric:<12}" + "".join(f"{results[m][metric]:>18.4f}" for m in methods))
    print("\n  HitRate@K -- фактична наступна посада серед K передбачених;")
    print("  TP@1 -- передбачений перехід трапляється серед відкладених реальних переходів.")