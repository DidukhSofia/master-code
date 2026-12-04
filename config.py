

# """
# config.py
# ========================
# Єдине місце для шляхів до файлів та гіперпараметрів усього пайплайна.
# Змініть тут -- і зміна підхопиться в усіх модулях.
# """

# from dataclasses import dataclass, field
# from typing import List, Optional


# @dataclass
# class DataConfig:
#     cv_csv: str = "processed_cv_data.csv"
#     vac_csv: str = "processed_vacancies.csv"
#     experience_csv: str = "processed_experience.csv"   # історія посад (якщо є)
#     cv_embeddings_npy: str = "cv_embeddings.npy"        # SBERT, 384-dim (з курсової)
#     vac_embeddings_npy: str = "vacancy_embeddings.npy"

#     cv_skills_col: str = "skills"
#     vac_skills_col: str = "text_features"
#     vac_title_col: str = "title"
#     vac_level_col: str = "experience_level"
#     cv_title_col: str = "current_title"   # поточна посада кандидата (остання в хронології)
#     cv_person_col: str = "person_id"
#     vac_id_col: str = "vacancy_id"


# @dataclass
# class GraphConfig:
#     top_n_skills: int = 600
#     # Розрідження графа навичок. Повний граф спільної появи на реальному
#     # датасеті майже повний (>90% можливих пар), що робить його
#     # неінформативним і не вміщується в пам'ять при навчанні Node2Vec.
#     # Тому залишаємо лише найсильніші ребра так, щоб щільність графа
#     # дорівнювала skill_graph_density (частка від N(N-1)/2 можливих пар).
#     # Поріг ваги обчислюється з даних і друкується під час побудови.
#     # Якщо skill_graph_density=None -- використовується фіксований поріг
#     # min_skill_edge_weight.
#     skill_graph_density: Optional[float] = 0.045
#     min_skill_edge_weight: int = 750
#     min_transition_count: int = 2

#     skill_embedding_dim: int = 64
#     position_embedding_dim: int = 64
#     node2vec_walk_length: int = 20
#     node2vec_num_walks: int = 150
#     skill_graph_p: float = 1.0
#     skill_graph_q: float = 1.0
#     position_graph_p: float = 1.0
#     position_graph_q: float = 0.5   # q<1 -> заохочує послідовну "глибинну" структуру


# @dataclass
# class ModelConfig:
#     text_dim: int = 384
#     graph_dim: int = 128            # skill_embedding_dim + position_embedding_dim
#     projection_dim: int = 128
#     tower_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
#     dropout_rate: float = 0.2
#     temperature: float = 0.1        # tau: sigmoid(cos / tau), див. підрозділ 1.6
#     l2_lambda: float = 0.001
#     learning_rate: float = 0.0003
#     epochs: int = 20
#     batch_size: int = 512


# @dataclass
# class TrainingPairsConfig:
#     num_positive_per_cv: int = 10
#     num_negative_per_cv: int = 10
#     sample_cv_size: int = 5000
#     random_negative_share: float = 0.5   # частка випадкових негативів (решта -- hard negatives)


# @dataclass
# class EvalConfig:
#     seed: int = 42
#     k_values: List[int] = field(default_factory=lambda: [5, 10, 20])
#     n_test_cv: int = 1000

#     # Еталон для метрик ранжування -- за перетином навичок (коефіцієнт Отіаї),
#     # незалежно від SBERT, на якому навчаються моделі й ранжує baseline.
#     gt_top_n: int = 20            # розмір еталонної множини для кандидата
#     gt_min_overlap: int = 2       # мінімум спільних навичок, щоб вакансія могла бути релевантною

#     # Прогноз наступної посади на відкладеній вибірці кандидатів
#     trajectory_holdout_share: float = 0.1
#     trajectory_k_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10])




"""
config.py
========================
Єдине місце для шляхів до файлів та гіперпараметрів усього пайплайна.
Змініть тут -- і зміна підхопиться в усіх модулях.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    cv_csv: str = "processed_cv_data.csv"
    vac_csv: str = "processed_vacancies.csv"
    experience_csv: str = "processed_experience.csv"   # історія посад (якщо є)
    cv_embeddings_npy: str = "cv_embeddings.npy"        # SBERT, 384-dim (з курсової)
    vac_embeddings_npy: str = "vacancy_embeddings.npy"

    cv_skills_col: str = "skills"
    vac_skills_col: str = "text_features"
    vac_title_col: str = "title"
    vac_level_col: str = "experience_level"
    cv_title_col: str = "current_title"   # поточна посада кандидата (остання в хронології)
    cv_person_col: str = "person_id"
    vac_id_col: str = "vacancy_id"


@dataclass
class GraphConfig:
    top_n_skills: int = 600
    # Розрідження графа навичок. Повний граф спільної появи на реальному
    # датасеті майже повний (>90% можливих пар), що робить його
    # неінформативним і не вміщується в пам'ять при навчанні Node2Vec.
    # Тому залишаємо лише найсильніші ребра так, щоб щільність графа
    # дорівнювала skill_graph_density (частка від N(N-1)/2 можливих пар).
    # Поріг ваги обчислюється з даних і друкується під час побудови.
    # Якщо skill_graph_density=None -- використовується фіксований поріг
    # min_skill_edge_weight.
    skill_graph_density: Optional[float] = 0.045
    min_skill_edge_weight: int = 750
    min_transition_count: int = 2

    skill_embedding_dim: int = 64
    position_embedding_dim: int = 64
    node2vec_walk_length: int = 20
    node2vec_num_walks: int = 150
    skill_graph_p: float = 1.0
    skill_graph_q: float = 1.0
    position_graph_p: float = 1.0
    position_graph_q: float = 0.5   # q<1 -> заохочує послідовну "глибинну" структуру


@dataclass
class ModelConfig:
    text_dim: int = 384
    graph_dim: int = 128            # skill_embedding_dim + position_embedding_dim
    projection_dim: int = 128
    tower_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout_rate: float = 0.2
    temperature: float = 0.1        # tau: sigmoid(cos / tau), див. підрозділ 1.6
    l2_lambda: float = 0.001
    learning_rate: float = 0.0003
    epochs: int = 40                # EarlyStopping зупинить раніше, якщо покращення припиниться
    batch_size: int = 512


@dataclass
class TrainingPairsConfig:
    num_positive_per_cv: int = 10
    num_negative_per_cv: int = 10
    sample_cv_size: int = 5000
    random_negative_share: float = 0.5   # частка випадкових негативів (решта -- hard negatives)


@dataclass
class EvalConfig:
    seed: int = 42
    k_values: List[int] = field(default_factory=lambda: [5, 10, 20])
    n_test_cv: int = 1000

    # Еталон для метрик ранжування -- за перетином навичок (коефіцієнт Отіаї),
    # незалежно від SBERT, на якому навчаються моделі й ранжує baseline.
    gt_top_n: int = 20            # розмір еталонної множини для кандидата
    gt_min_overlap: int = 2       # мінімум спільних навичок, щоб вакансія могла бути релевантною

    # Прогноз наступної посади на відкладеній вибірці кандидатів
    trajectory_holdout_share: float = 0.1
    trajectory_k_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10])