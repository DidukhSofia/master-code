"""
training_pairs.py
========================
Формування навчальної вибірки для гібридної моделі.

Мітка релевантності (1/0) визначається косинусною схожістю ТЕКСТОВИХ
(SBERT) векторів -- так само, як у базовому підході, це дає об'єктивний,
незалежний від графа критерій "хороша пара / погана пара". Графова
частина ознак додається як ДОДАТКОВА інформація до вже сформованих пар,
а не як окреме джерело міток -- це важливо: інакше метод оцінки моделі
через ту саму текстову cosine similarity був би некоректним (data leakage
у зворотному напрямку).

Негативний семплінг -- комбінований: половина випадкових негативів
(вакансії з дуже низькою схожістю), половина "важких" негативів
(середня схожість, не є ідеальним матчем) -- змушує модель розрізняти
тонкі відмінності між схожими вакансіями.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import TrainingPairsConfig


def generate_training_pairs(features: dict, cfg: TrainingPairsConfig, batch_size=1000):
    """
    features -- словник з features.build_hybrid_embeddings():
                {'cv_text', 'cv_graph', 'vac_text', 'vac_graph'}
    Повертає словник масивів, готових для model.fit():
                {'cv_text', 'cv_graph', 'vac_text', 'vac_graph', 'y'}
    """
    cv_text, cv_graph = features['cv_text'], features['cv_graph']
    vac_text, vac_graph = features['vac_text'], features['vac_graph']

    n_cv, n_vac = len(cv_text), len(vac_text)

    if cfg.sample_cv_size and cfg.sample_cv_size < n_cv:
        cv_indices = np.random.choice(n_cv, cfg.sample_cv_size, replace=False)
        print(f"   Використано {cfg.sample_cv_size:,} CV з {n_cv:,}")
    else:
        cv_indices = np.arange(n_cv)
        print(f"   Використано всі {n_cv:,} CV")

    pairs = {'cv_text': [], 'cv_graph': [], 'vac_text': [], 'vac_graph': [], 'y': []}

    def append_pair(cv_idx, vac_idx, label):
        pairs['cv_text'].append(cv_text[cv_idx])
        pairs['cv_graph'].append(cv_graph[cv_idx])
        pairs['vac_text'].append(vac_text[vac_idx])
        pairs['vac_graph'].append(vac_graph[vac_idx])
        pairs['y'].append(label)

    # --- позитивні пари: топ-K найсхожіших вакансій для кожного CV ---
    for i in range(0, len(cv_indices), batch_size):
        batch = cv_indices[i:i + batch_size]
        sims = cosine_similarity(cv_text[batch], vac_text)
        for j, cv_idx in enumerate(batch):
            top = sims[j].argsort()[-cfg.num_positive_per_cv:][::-1]
            for vac_idx in top:
                append_pair(cv_idx, vac_idx, 1)

    n_positive = sum(pairs['y'])
    print(f"   Позитивних пар: {n_positive:,}")

    # --- негативні пари: комбінація випадкових та "важких" ---
    n_random = int(cfg.num_negative_per_cv * cfg.random_negative_share)
    n_hard = cfg.num_negative_per_cv - n_random

    for i in range(0, len(cv_indices), batch_size):
        batch = cv_indices[i:i + batch_size]
        sims = cosine_similarity(cv_text[batch], vac_text)
        for j, cv_idx in enumerate(batch):
            sorted_idx = sims[j].argsort()
            random_pool = sorted_idx[:int(n_vac * 0.3)]
            hard_pool = sorted_idx[int(n_vac * 0.3):int(n_vac * 0.7)]

            random_neg = np.random.choice(random_pool, min(n_random, len(random_pool)), replace=False)
            hard_neg = np.random.choice(hard_pool, min(n_hard, len(hard_pool)), replace=False)

            for vac_idx in np.concatenate([random_neg, hard_neg]):
                append_pair(cv_idx, vac_idx, 0)

    n_negative = len(pairs['y']) - n_positive
    print(f"   Негативних пар: {n_negative:,}")

    # --- перемішування ---
    perm = np.random.permutation(len(pairs['y']))
    out = {
        'cv_text': np.array(pairs['cv_text'], dtype=np.float32)[perm],
        'cv_graph': np.array(pairs['cv_graph'], dtype=np.float32)[perm],
        'vac_text': np.array(pairs['vac_text'], dtype=np.float32)[perm],
        'vac_graph': np.array(pairs['vac_graph'], dtype=np.float32)[perm],
        'y': np.array(pairs['y'], dtype=np.float32)[perm],
    }

    print(f"\nВсього пар: {len(out['y']):,}  "
          f"(позитивних {out['y'].mean() * 100:.1f}%)")
    return out


def train_val_split(pairs: dict, test_size=0.2, seed=42):
    from sklearn.model_selection import train_test_split

    idx_train, idx_val = train_test_split(
        np.arange(len(pairs['y'])), test_size=test_size,
        random_state=seed, stratify=pairs['y'],
    )

    def subset(idx):
        return {k: v[idx] for k, v in pairs.items()}

    return subset(idx_train), subset(idx_val)


def to_model_inputs(pair_subset: dict):
    """Формує (inputs, y) у порядку, очікуваному model.HybridTwoTower."""
    inputs = [pair_subset['cv_text'], pair_subset['cv_graph'],
              pair_subset['vac_text'], pair_subset['vac_graph']]
    return inputs, pair_subset['y']


def to_text_only_inputs(pair_subset: dict):
    """
    Формує (inputs, y) у порядку, очікуваному text_only_model.TextOnlyTwoTower.
    Бере ТІ САМІ пари (cv, vacancy, label), що й гібридна модель -- просто
    відкидає графову частину ознак. Це гарантує, що обидві моделі бачать
    однакові приклади під час навчання, і різниця в метриках пояснюється
    лише наявністю/відсутністю графової модальності, а не різним семплюванням.
    """
    inputs = [pair_subset['cv_text'], pair_subset['vac_text']]
    return inputs, pair_subset['y']
