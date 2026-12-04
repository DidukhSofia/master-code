# """
# main.py
# ========================
# Наскрізний пайплайн магістерської роботи:

#     дані -> графи -> Node2Vec -> гібридні вектори -> навчання моделі
#          -> рекомендаційна система -> траєкторії -> порівняльна оцінка

# Запуск: python main.py
# """

# import dataclasses
# import pickle

# import numpy as np

# from config import DataConfig, GraphConfig, ModelConfig, TrainingPairsConfig, EvalConfig
# from data_processing import load_data
# from graphs import build_graphs, person_title_sequences
# from graph_embeddings import train_graph_embeddings
# from features import build_hybrid_embeddings
# from model import HybridTwoTower
# from text_only_model import TextOnlyTwoTower
# from training_pairs import (
#     generate_training_pairs, train_val_split, to_model_inputs, to_text_only_inputs,
# )
# from recommender import CareerRecommenderSystem
# from evaluation import (
#     build_skill_ground_truth, evaluate_ranking, print_comparison,
#     split_persons, evaluate_next_step_prediction, print_trajectory_results,
# )


# def main():
#     data_cfg = DataConfig()
#     graph_cfg = GraphConfig()
#     model_cfg = ModelConfig()
#     pairs_cfg = TrainingPairsConfig()
#     eval_cfg = EvalConfig()

#     np.random.seed(eval_cfg.seed)

#     # 1. Дані -----------------------------------------------------------
#     bundle = load_data(data_cfg)

#     # Відкладаємо частину кандидатів: їхні переходи НЕ потрапляють у граф
#     # посад і використовуються лише для оцінки прогнозу наступної посади.
#     test_sequences = {}
#     graph_bundle = bundle
#     if bundle.has_experience_history:
#         train_exp, test_exp = split_persons(
#             bundle.df_experience, eval_cfg.trajectory_holdout_share, eval_cfg.seed,
#             person_col=data_cfg.cv_person_col,
#         )
#         graph_bundle = dataclasses.replace(bundle, df_experience=train_exp)
#         test_sequences = person_title_sequences(test_exp, person_col=data_cfg.cv_person_col)

#     # 2. Графи ------------------------------------------------------------
#     skill_graph, position_graph = build_graphs(graph_bundle, graph_cfg, data_cfg)
#     with open("skill_graph.gpickle", "wb") as f:
#         pickle.dump(skill_graph, f)
#     with open("position_graph.gpickle", "wb") as f:
#         pickle.dump(position_graph, f)

#     # 3. Node2Vec ----------------------------------------------------------
#     skill_store, position_store = train_graph_embeddings(skill_graph, position_graph, graph_cfg)
#     skill_store.save("skill_embeddings.npz")
#     position_store.save("position_embeddings.npz")

#     # 4. Гібридні вектори -----------------------------------------------------
#     features = build_hybrid_embeddings(
#         bundle.df_cv, bundle.df_vac, bundle.cv_embeddings, bundle.vac_embeddings,
#         skill_store, position_store,
#         cv_skills_col=data_cfg.cv_skills_col, vac_skills_col=data_cfg.vac_skills_col,
#         cv_title_col=data_cfg.cv_title_col, vac_title_col=data_cfg.vac_title_col,
#     )

#     # 5. Навчальні пари (СПІЛЬНІ для обох моделей -- ключове для чесного порівняння)
#     pairs = generate_training_pairs(features, pairs_cfg)
#     train_pairs, val_pairs = train_val_split(pairs)

#     model_cfg.graph_dim = graph_cfg.skill_embedding_dim + graph_cfg.position_embedding_dim

#     # 5a. Гібридна модель (текст + граф) ---------------------------------------
#     print("\n" + "=" * 70)
#     print("НАВЧАННЯ HYBRID TWO-TOWER (текст + граф)")
#     print("=" * 70)
#     hybrid_inputs_train, y_train = to_model_inputs(train_pairs)
#     hybrid_inputs_val, y_val = to_model_inputs(val_pairs)

#     tower = HybridTwoTower(model_cfg)
#     tower.build()
#     tower.summary()
#     tower.fit(hybrid_inputs_train, y_train, hybrid_inputs_val, y_val)
#     tower.save("hybrid_two_tower")

#     # 5b. Text-only модель (той самий ModelConfig, ТІ САМІ пари, без графа) ----
#     print("\n" + "=" * 70)
#     print("НАВЧАННЯ TEXT-ONLY TWO-TOWER (еквівалент моделі з курсової)")
#     print("=" * 70)
#     text_inputs_train, y_train_text = to_text_only_inputs(train_pairs)
#     text_inputs_val, y_val_text = to_text_only_inputs(val_pairs)

#     text_tower = TextOnlyTwoTower(model_cfg)
#     text_tower.build()
#     text_tower.summary()
#     text_tower.fit(text_inputs_train, y_train_text, text_inputs_val, y_val_text)
#     text_tower.save("text_only_two_tower")

#     # 6. Рекомендаційна система -------------------------------------------------
#     recommender = CareerRecommenderSystem(
#         tower_model=tower,
#         df_cv=bundle.df_cv, df_vac=bundle.df_vac,
#         cv_text_emb=bundle.cv_embeddings, vac_text_emb=bundle.vac_embeddings,
#         cv_graph_emb=features['cv_graph'], vac_graph_emb=features['vac_graph'],
#         position_graph=position_graph, position_store=position_store,
#         cv_skills_col=data_cfg.cv_skills_col, vac_skills_col=data_cfg.vac_skills_col,
#         vac_title_col=data_cfg.vac_title_col,
#         person_col=data_cfg.cv_person_col, vac_id_col=data_cfg.vac_id_col,
#         cv_title_col=data_cfg.cv_title_col,
#     )

#     # 7. Приклад для одного кандидата --------------------------------------------
#     sample_person_id = bundle.df_cv.iloc[0][data_cfg.cv_person_col]
#     print(f"\nРекомендації для кандидата {sample_person_id}:")
#     print(recommender.recommend_for_person(sample_person_id, top_k=10, return_scores=True))

#     print(f"\nКар'єрна траєкторія:")
#     trajectories = recommender.career_trajectory(sample_person_id)
#     for t in trajectories:
#         print(f"   {' -> '.join(t['path'])}  (P={t['path_probability']:.4f})")

#     # 7a. Skills Gap: кандидат vs вакансія з першого кроку траєкторії ------------
#     # Серед вакансій із назвою наступної посади береться та, що найближча
#     # до кандидата у просторі моделі. Якщо таких вакансій немає --
#     # найкраща рекомендована вакансія.
#     cv_idx = bundle.df_cv.index[bundle.df_cv[data_cfg.cv_person_col] == sample_person_id][0]
#     scores = recommender.vac_repr @ recommender.cv_repr[cv_idx]
#     target_vac_id, source = None, "найкраща рекомендована вакансія"
#     if trajectories:
#         next_title = trajectories[0]['path'][1]
#         same_title = np.where((recommender._vac_title_norm == next_title).to_numpy())[0]
#         if len(same_title):
#             best = same_title[scores[same_title].argmax()]
#             target_vac_id = bundle.df_vac.iloc[best][data_cfg.vac_id_col]
#             source = f"вакансія для першого кроку траєкторії ({next_title})"
#     if target_vac_id is None:
#         target_vac_id = bundle.df_vac.iloc[int(scores.argmax())][data_cfg.vac_id_col]

#     gap = recommender.skills_gap_analysis(sample_person_id, target_vac_id)
#     print(f"\nSkills Gap: кандидат {sample_person_id} -> "
#           f"{gap['vacancy_title']} ({gap['company']})")
#     print(f"   Джерело: {source}")
#     print(f"   Семантична схожість: {gap['semantic_score']}% ({gap['match_level']})")
#     print(f"   Збіг навичок: {gap['skills_match_pct']}%")
#     print(f"   Наявні навички ({len(gap['matching_skills'])}): "
#           f"{', '.join(gap['matching_skills'][:15]) or '-'}")
#     print(f"   Бракує навичок ({len(gap['missing_skills'])}): "
#           f"{', '.join(gap['missing_skills'][:15]) or '-'}")
#     print(f"   Досвід: {gap['experience_status'] or 'немає даних'}")

#     # 8. Ранжування вакансій: Baseline / Text-only / Hybrid ------------------
#     print("\n" + "=" * 70)
#     print("ОЦІНЮВАННЯ")
#     print("=" * 70)
#     # Репрезентації text-only моделі для ВСІХ кандидатів/вакансій -- так само,
#     # як recommender.cv_repr обчислюється для повного датасету.
#     cv_repr_text_only = text_tower.encode_cv(bundle.cv_embeddings)
#     vac_repr_text_only = text_tower.encode_vacancy(bundle.vac_embeddings)

#     rng = np.random.default_rng(eval_cfg.seed)
#     test_cv_indices = rng.choice(len(bundle.cv_embeddings), eval_cfg.n_test_cv, replace=False)
#     ground_truth = build_skill_ground_truth(
#         bundle.df_cv, bundle.df_vac, test_cv_indices, eval_cfg,
#         cv_skills_col=data_cfg.cv_skills_col, vac_skills_col=data_cfg.vac_skills_col,
#     )

#     baseline_summary = evaluate_ranking(
#         bundle.cv_embeddings, bundle.vac_embeddings, ground_truth,
#         bundle.vac_embeddings, eval_cfg,
#     )
#     text_only_summary = evaluate_ranking(
#         cv_repr_text_only, vac_repr_text_only, ground_truth,
#         bundle.vac_embeddings, eval_cfg,
#     )
#     hybrid_summary = evaluate_ranking(
#         recommender.cv_repr, recommender.vac_repr, ground_truth,
#         bundle.vac_embeddings, eval_cfg,
#     )
#     print_comparison(baseline_summary, text_only_summary, hybrid_summary,
#                      eval_cfg.k_values, len(ground_truth))

#     # 9. Прогноз наступної посади на відкладеній вибірці ------------------------
#     if test_sequences:
#         print("\nОцінка прогнозу наступної посади...")
#         from sentence_transformers import SentenceTransformer
#         import torch
#         device = 'mps' if torch.backends.mps.is_available() else 'cpu'
#         sbert = SentenceTransformer('all-MiniLM-L6-v2', device=device)

#         def text_encoder(texts):
#             return sbert.encode(list(texts), batch_size=256, convert_to_numpy=True,
#                                 normalize_embeddings=True, show_progress_bar=False)

#         trajectory_results = evaluate_next_step_prediction(
#             test_sequences, recommender.trajectory_engine,
#             eval_cfg.trajectory_k_values, text_encoder=text_encoder,
#         )
#         print_trajectory_results(trajectory_results)


# if __name__ == "__main__":
#     main()


"""
main.py
========================
Наскрізний пайплайн магістерської роботи:

    дані -> графи -> Node2Vec -> гібридні вектори -> навчання моделі
         -> рекомендаційна система -> траєкторії -> порівняльна оцінка

Запуск: python main.py
"""

import os
import sys

# Відтворюваність: фіксуємо PYTHONHASHSEED (порядок множин рядків і
# хешування слів у gensim залежать від нього). Його можна задати лише
# до запуску інтерпретатора, тому за потреби перезапускаємо скрипт.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import dataclasses
import pickle

import numpy as np
import tensorflow as tf

SEED = 42
tf.keras.utils.set_random_seed(SEED)          # python random, numpy, tensorflow
tf.config.experimental.enable_op_determinism()  # детерміновані операції TensorFlow

from config import DataConfig, GraphConfig, ModelConfig, TrainingPairsConfig, EvalConfig
from data_processing import load_data
from graphs import build_graphs, person_title_sequences
from graph_embeddings import train_graph_embeddings
from features import build_hybrid_embeddings
from model import HybridTwoTower
from text_only_model import TextOnlyTwoTower
from training_pairs import (
    generate_training_pairs, train_val_split, to_model_inputs, to_text_only_inputs,
)
from recommender import CareerRecommenderSystem
from evaluation import (
    build_skill_ground_truth, evaluate_ranking, print_comparison,
    split_persons, evaluate_next_step_prediction, print_trajectory_results,
)


def main():
    data_cfg = DataConfig()
    graph_cfg = GraphConfig()
    model_cfg = ModelConfig()
    pairs_cfg = TrainingPairsConfig()
    eval_cfg = EvalConfig()

    np.random.seed(eval_cfg.seed)

    # 1. Дані -----------------------------------------------------------
    bundle = load_data(data_cfg)

    # Відкладаємо частину кандидатів: їхні переходи НЕ потрапляють у граф
    # посад і використовуються лише для оцінки прогнозу наступної посади.
    test_sequences = {}
    graph_bundle = bundle
    if bundle.has_experience_history:
        train_exp, test_exp = split_persons(
            bundle.df_experience, eval_cfg.trajectory_holdout_share, eval_cfg.seed,
            person_col=data_cfg.cv_person_col,
        )
        graph_bundle = dataclasses.replace(bundle, df_experience=train_exp)
        test_sequences = person_title_sequences(test_exp, person_col=data_cfg.cv_person_col)

    # 2. Графи ------------------------------------------------------------
    skill_graph, position_graph = build_graphs(graph_bundle, graph_cfg, data_cfg)
    with open("skill_graph.gpickle", "wb") as f:
        pickle.dump(skill_graph, f)
    with open("position_graph.gpickle", "wb") as f:
        pickle.dump(position_graph, f)

    # 3. Node2Vec ----------------------------------------------------------
    skill_store, position_store = train_graph_embeddings(skill_graph, position_graph, graph_cfg)
    skill_store.save("skill_embeddings.npz")
    position_store.save("position_embeddings.npz")

    # 4. Гібридні вектори -----------------------------------------------------
    features = build_hybrid_embeddings(
        bundle.df_cv, bundle.df_vac, bundle.cv_embeddings, bundle.vac_embeddings,
        skill_store, position_store,
        cv_skills_col=data_cfg.cv_skills_col, vac_skills_col=data_cfg.vac_skills_col,
        cv_title_col=data_cfg.cv_title_col, vac_title_col=data_cfg.vac_title_col,
    )

    # 5. Навчальні пари (СПІЛЬНІ для обох моделей -- ключове для чесного порівняння)
    pairs = generate_training_pairs(features, pairs_cfg)
    train_pairs, val_pairs = train_val_split(pairs)

    model_cfg.graph_dim = graph_cfg.skill_embedding_dim + graph_cfg.position_embedding_dim

    # 5a. Гібридна модель (текст + граф) ---------------------------------------
    print("\n" + "=" * 70)
    print("НАВЧАННЯ HYBRID TWO-TOWER (текст + граф)")
    print("=" * 70)
    hybrid_inputs_train, y_train = to_model_inputs(train_pairs)
    hybrid_inputs_val, y_val = to_model_inputs(val_pairs)

    tower = HybridTwoTower(model_cfg)
    tower.build()
    tower.summary()
    tower.fit(hybrid_inputs_train, y_train, hybrid_inputs_val, y_val)
    tower.save("hybrid_two_tower")

    # 5b. Text-only модель (той самий ModelConfig, ТІ САМІ пари, без графа) ----
    print("\n" + "=" * 70)
    print("НАВЧАННЯ TEXT-ONLY TWO-TOWER (контрольна модель лише на текстових векторах)")
    print("=" * 70)
    text_inputs_train, y_train_text = to_text_only_inputs(train_pairs)
    text_inputs_val, y_val_text = to_text_only_inputs(val_pairs)

    text_tower = TextOnlyTwoTower(model_cfg)
    text_tower.build()
    text_tower.summary()
    text_tower.fit(text_inputs_train, y_train_text, text_inputs_val, y_val_text)
    text_tower.save("text_only_two_tower")

    # 6. Рекомендаційна система -------------------------------------------------
    recommender = CareerRecommenderSystem(
        tower_model=tower,
        df_cv=bundle.df_cv, df_vac=bundle.df_vac,
        cv_text_emb=bundle.cv_embeddings, vac_text_emb=bundle.vac_embeddings,
        cv_graph_emb=features['cv_graph'], vac_graph_emb=features['vac_graph'],
        position_graph=position_graph, position_store=position_store,
        cv_skills_col=data_cfg.cv_skills_col, vac_skills_col=data_cfg.vac_skills_col,
        vac_title_col=data_cfg.vac_title_col,
        person_col=data_cfg.cv_person_col, vac_id_col=data_cfg.vac_id_col,
        cv_title_col=data_cfg.cv_title_col,
    )

    # 7. Приклад для одного кандидата --------------------------------------------
    sample_person_id = bundle.df_cv.iloc[0][data_cfg.cv_person_col]
    print(f"\nРекомендації для кандидата {sample_person_id}:")
    print(recommender.recommend_for_person(sample_person_id, top_k=10, return_scores=True))

    print(f"\nКар'єрна траєкторія:")
    trajectories = recommender.career_trajectory(sample_person_id)
    for t in trajectories:
        print(f"   {' -> '.join(t['path'])}  (P={t['path_probability']:.4f})")

    # 7b. Багатокрокові траєкторії: по 2 найімовірніші шляхи для 1, 2 і 3 кроків
    print(f"\nБагатокрокові кар'єрні траєкторії:")
    multi = recommender.career_trajectory(sample_person_id, per_hop=2, max_hops=3)
    for t in multi:
        print(f"   [{len(t['steps'])} крок(и)] {' -> '.join(t['path'])}  "
              f"(P={t['path_probability']:.6f})")
        for st in t['steps']:
            gap = st.get('skills_gap')
            if gap:
                missing = ', '.join(gap['missing_skills'][:5]) or '-'
                print(f"        {st['from']} -> {st['to']} (P={st['probability']}): "
                      f"Match {gap['skills_match_pct']}%, бракує: {missing}")
            else:
                print(f"        {st['from']} -> {st['to']} (P={st['probability']}): "
                      f"немає вакансій з такою назвою")

    # 7a. Skills Gap: кандидат vs вакансія з першого кроку траєкторії ------------
    # Серед вакансій із назвою наступної посади береться та, що найближча
    # до кандидата у просторі моделі. Якщо таких вакансій немає --
    # найкраща рекомендована вакансія.
    cv_idx = bundle.df_cv.index[bundle.df_cv[data_cfg.cv_person_col] == sample_person_id][0]
    scores = recommender.vac_repr @ recommender.cv_repr[cv_idx]
    target_vac_id, source = None, "найкраща рекомендована вакансія"
    if trajectories:
        next_title = trajectories[0]['path'][1]
        same_title = np.where((recommender._vac_title_norm == next_title).to_numpy())[0]
        if len(same_title):
            best = same_title[scores[same_title].argmax()]
            target_vac_id = bundle.df_vac.iloc[best][data_cfg.vac_id_col]
            source = f"вакансія для першого кроку траєкторії ({next_title})"
    if target_vac_id is None:
        target_vac_id = bundle.df_vac.iloc[int(scores.argmax())][data_cfg.vac_id_col]

    gap = recommender.skills_gap_analysis(sample_person_id, target_vac_id)
    print(f"\nSkills Gap: кандидат {sample_person_id} -> "
          f"{gap['vacancy_title']} ({gap['company']})")
    print(f"   Джерело: {source}")
    print(f"   Семантична схожість: {gap['semantic_score']}% ({gap['match_level']})")
    print(f"   Збіг навичок: {gap['skills_match_pct']}%")
    print(f"   Наявні навички ({len(gap['matching_skills'])}): "
          f"{', '.join(gap['matching_skills'][:15]) or '-'}")
    print(f"   Бракує навичок ({len(gap['missing_skills'])}): "
          f"{', '.join(gap['missing_skills'][:15]) or '-'}")
    print(f"   Досвід: {gap['experience_status'] or 'немає даних'}")

    # 8. Ранжування вакансій: Baseline / Text-only / Hybrid ------------------
    print("\n" + "=" * 70)
    print("ОЦІНЮВАННЯ")
    print("=" * 70)
    # Репрезентації text-only моделі для ВСІХ кандидатів/вакансій -- так само,
    # як recommender.cv_repr обчислюється для повного датасету.
    cv_repr_text_only = text_tower.encode_cv(bundle.cv_embeddings)
    vac_repr_text_only = text_tower.encode_vacancy(bundle.vac_embeddings)

    rng = np.random.default_rng(eval_cfg.seed)
    test_cv_indices = rng.choice(len(bundle.cv_embeddings), eval_cfg.n_test_cv, replace=False)
    ground_truth = build_skill_ground_truth(
        bundle.df_cv, bundle.df_vac, test_cv_indices, eval_cfg,
        cv_skills_col=data_cfg.cv_skills_col, vac_skills_col=data_cfg.vac_skills_col,
    )

    baseline_summary = evaluate_ranking(
        bundle.cv_embeddings, bundle.vac_embeddings, ground_truth,
        bundle.vac_embeddings, eval_cfg,
    )
    text_only_summary = evaluate_ranking(
        cv_repr_text_only, vac_repr_text_only, ground_truth,
        bundle.vac_embeddings, eval_cfg,
    )
    hybrid_summary = evaluate_ranking(
        recommender.cv_repr, recommender.vac_repr, ground_truth,
        bundle.vac_embeddings, eval_cfg,
    )
    print_comparison(baseline_summary, text_only_summary, hybrid_summary,
                     eval_cfg.k_values, len(ground_truth))

    # 9. Прогноз наступної посади на відкладеній вибірці ------------------------
    if test_sequences:
        print("\nОцінка прогнозу наступної посади...")
        from sentence_transformers import SentenceTransformer
        import torch
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        sbert = SentenceTransformer('all-MiniLM-L6-v2', device=device)

        def text_encoder(texts):
            return sbert.encode(list(texts), batch_size=256, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)

        trajectory_results = evaluate_next_step_prediction(
            test_sequences, recommender.trajectory_engine,
            eval_cfg.trajectory_k_values, text_encoder=text_encoder,
        )
        print_trajectory_results(trajectory_results)


if __name__ == "__main__":
    main()