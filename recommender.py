

# """
# recommender.py
# ========================
# CareerRecommenderSystem -- фасад, що об'єднує модель, представлення,
# граф переходів і skills-gap у єдиний зручний інтерфейс, аналогічний
# VacancyRecommender з курсової роботи, але поверх гібридної архітектури.
# """

# import numpy as np

# from trajectory import TrajectoryEngine
# from skills_gap import skills_gap_analysis
# from data_processing import normalize_title


# class CareerRecommenderSystem:

#     def __init__(self, tower_model, df_cv, df_vac,
#                  cv_text_emb, vac_text_emb, cv_graph_emb, vac_graph_emb,
#                  position_graph, position_store,
#                  cv_skills_col='skills', vac_skills_col='text_features',
#                  vac_title_col='title', person_col='person_id', vac_id_col='vacancy_id',
#                  cv_title_col='current_title'):

#         self.model = tower_model
#         self.df_cv = df_cv
#         self.df_vac = df_vac
#         self.cv_text_emb = cv_text_emb
#         self.vac_text_emb = vac_text_emb
#         self.cv_skills_col = cv_skills_col
#         self.vac_skills_col = vac_skills_col
#         self.vac_title_col = vac_title_col
#         self.person_col = person_col
#         self.vac_id_col = vac_id_col
#         self.cv_title_col = cv_title_col
#         self._vac_title_norm = df_vac[vac_title_col].map(normalize_title)

#         print("Обчислення репрезентацій кандидатів і вакансій...")
#         self.cv_repr = tower_model.encode_cv(cv_text_emb, cv_graph_emb)
#         self.vac_repr = tower_model.encode_vacancy(vac_text_emb, vac_graph_emb)

#         self.trajectory_engine = TrajectoryEngine(position_graph, position_store)
#         print("Система готова")

#     # ------------------------------------------------------------------
#     def recommend_for_person(self, person_id, top_k=10, return_scores=False):
#         cv_idx = self.df_cv[self.df_cv[self.person_col] == person_id].index[0]
#         cv_vec = self.cv_repr[cv_idx].reshape(1, -1)
#         scores = np.dot(cv_vec, self.vac_repr.T)[0]

#         top_idx = scores.argsort()[-top_k:][::-1]
#         recs = self.df_vac.iloc[top_idx].copy()
#         recs['similarity_score'] = scores[top_idx]
#         recs = recs.drop_duplicates(subset=['title', 'company_name']).head(top_k)

#         if not return_scores:
#             recs = recs.drop(columns=['similarity_score'])
#         return recs

#     # ------------------------------------------------------------------
#     def career_trajectory(self, person_id, current_title=None, target_title=None):
#         """
#         Замінює наївний career_trajectory() з курсової. Якщо current_title
#         не заданий, береться поточна посада кандидата з його хронології;
#         лише якщо її немає -- посада з найкращої рекомендації як проксі.
#         """
#         if current_title is None and self.cv_title_col in self.df_cv.columns:
#             cv_title = self.df_cv.loc[self.df_cv[self.person_col] == person_id,
#                                       self.cv_title_col].iloc[0]
#             current_title = normalize_title(cv_title)
#         if current_title is None:
#             top_rec = self.recommend_for_person(person_id, top_k=1, return_scores=True)
#             current_title = top_rec.iloc[0][self.vac_title_col] if not top_rec.empty else None
#         if current_title is None:
#             return []

#         def gap_fn(step_title):
#             vac_matches = self.df_vac[self._vac_title_norm == step_title]
#             if vac_matches.empty:
#                 return None
#             vac_row = vac_matches.iloc[0]
#             vac_idx = vac_matches.index[0]
#             cv_row = self.df_cv[self.df_cv[self.person_col] == person_id].iloc[0]
#             cv_idx = self.df_cv[self.df_cv[self.person_col] == person_id].index[0]
#             return skills_gap_analysis(
#                 cv_row, vac_row,
#                 self.cv_text_emb[cv_idx], self.vac_text_emb[vac_idx],
#                 self.cv_repr[cv_idx], self.vac_repr[vac_idx],
#                 self.cv_skills_col, self.vac_skills_col,
#             )

#         return self.trajectory_engine.build_trajectory(
#             current_title, target_title, skills_gap_fn=gap_fn,
#         )

#     # ------------------------------------------------------------------
#     def skills_gap_analysis(self, person_id, target_vacancy_id):
#         cv_row = self.df_cv[self.df_cv[self.person_col] == person_id].iloc[0]
#         vac_row = self.df_vac[self.df_vac[self.vac_id_col] == target_vacancy_id].iloc[0]
#         cv_idx = self.df_cv[self.df_cv[self.person_col] == person_id].index[0]
#         vac_idx = self.df_vac[self.df_vac[self.vac_id_col] == target_vacancy_id].index[0]

#         return skills_gap_analysis(
#             cv_row, vac_row,
#             self.cv_text_emb[cv_idx], self.vac_text_emb[vac_idx],
#             self.cv_repr[cv_idx], self.vac_repr[vac_idx],
#             self.cv_skills_col, self.vac_skills_col,
#         )



"""
recommender.py
========================
CareerRecommenderSystem -- фасад, що об'єднує модель, представлення,
граф переходів і skills-gap у єдиний зручний інтерфейс, аналогічний
VacancyRecommender поверх гібридної двовежної архітектури.
"""

import numpy as np

from trajectory import TrajectoryEngine
from skills_gap import skills_gap_analysis
from data_processing import normalize_title


class CareerRecommenderSystem:

    def __init__(self, tower_model, df_cv, df_vac,
                 cv_text_emb, vac_text_emb, cv_graph_emb, vac_graph_emb,
                 position_graph, position_store,
                 cv_skills_col='skills', vac_skills_col='text_features',
                 vac_title_col='title', person_col='person_id', vac_id_col='vacancy_id',
                 cv_title_col='current_title'):

        self.model = tower_model
        self.df_cv = df_cv
        self.df_vac = df_vac
        self.cv_text_emb = cv_text_emb
        self.vac_text_emb = vac_text_emb
        self.cv_skills_col = cv_skills_col
        self.vac_skills_col = vac_skills_col
        self.vac_title_col = vac_title_col
        self.person_col = person_col
        self.vac_id_col = vac_id_col
        self.cv_title_col = cv_title_col
        self._vac_title_norm = df_vac[vac_title_col].map(normalize_title)

        print("Обчислення репрезентацій кандидатів і вакансій...")
        self.cv_repr = tower_model.encode_cv(cv_text_emb, cv_graph_emb)
        self.vac_repr = tower_model.encode_vacancy(vac_text_emb, vac_graph_emb)

        self.trajectory_engine = TrajectoryEngine(position_graph, position_store)
        print("Система готова")

    # ------------------------------------------------------------------
    def recommend_for_person(self, person_id, top_k=10, return_scores=False):
        cv_idx = self.df_cv[self.df_cv[self.person_col] == person_id].index[0]
        cv_vec = self.cv_repr[cv_idx].reshape(1, -1)
        scores = np.dot(cv_vec, self.vac_repr.T)[0]

        top_idx = scores.argsort()[-top_k:][::-1]
        recs = self.df_vac.iloc[top_idx].copy()
        recs['similarity_score'] = scores[top_idx]
        recs = recs.drop_duplicates(subset=['title', 'company_name']).head(top_k)

        if not return_scores:
            recs = recs.drop(columns=['similarity_score'])
        return recs

    # ------------------------------------------------------------------
    def career_trajectory(self, person_id, current_title=None, target_title=None,
                          per_hop=None, max_hops=4):
        """
        Будує траєкторію як найімовірніший шлях у графі посад. Якщо current_title
        не заданий, береться поточна посада кандидата з його хронології;
        лише якщо її немає -- посада з найкращої рекомендації як проксі.
        """
        if current_title is None and self.cv_title_col in self.df_cv.columns:
            cv_title = self.df_cv.loc[self.df_cv[self.person_col] == person_id,
                                      self.cv_title_col].iloc[0]
            current_title = normalize_title(cv_title)
        if current_title is None:
            top_rec = self.recommend_for_person(person_id, top_k=1, return_scores=True)
            current_title = top_rec.iloc[0][self.vac_title_col] if not top_rec.empty else None
        if current_title is None:
            return []

        def gap_fn(step_title):
            vac_matches = self.df_vac[self._vac_title_norm == step_title]
            if vac_matches.empty:
                return None
            cv_row = self.df_cv[self.df_cv[self.person_col] == person_id].iloc[0]
            cv_idx = self.df_cv[self.df_cv[self.person_col] == person_id].index[0]
            # серед вакансій з цією назвою -- найближча до кандидата за гібридною моделлю
            pos = np.where((self._vac_title_norm == step_title).to_numpy())[0]
            best = pos[(self.vac_repr[pos] @ self.cv_repr[cv_idx]).argmax()]
            vac_row = self.df_vac.iloc[best]
            vac_idx = best
            return skills_gap_analysis(
                cv_row, vac_row,
                self.cv_text_emb[cv_idx], self.vac_text_emb[vac_idx],
                self.cv_repr[cv_idx], self.vac_repr[vac_idx],
                self.cv_skills_col, self.vac_skills_col,
            )

        return self.trajectory_engine.build_trajectory(
            current_title, target_title, skills_gap_fn=gap_fn,
            per_hop=per_hop, max_hops=max_hops,
        )

    # ------------------------------------------------------------------
    def skills_gap_analysis(self, person_id, target_vacancy_id):
        cv_row = self.df_cv[self.df_cv[self.person_col] == person_id].iloc[0]
        vac_row = self.df_vac[self.df_vac[self.vac_id_col] == target_vacancy_id].iloc[0]
        cv_idx = self.df_cv[self.df_cv[self.person_col] == person_id].index[0]
        vac_idx = self.df_vac[self.df_vac[self.vac_id_col] == target_vacancy_id].index[0]

        return skills_gap_analysis(
            cv_row, vac_row,
            self.cv_text_emb[cv_idx], self.vac_text_emb[vac_idx],
            self.cv_repr[cv_idx], self.vac_repr[vac_idx],
            self.cv_skills_col, self.vac_skills_col,
        )