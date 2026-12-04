"""
skills_gap.py
========================
Аналіз розриву в навичках між кандидатом і цільовою вакансією/посадою.

Токенізація і множинні операції (matching / missing / extra) перевикористані
з курсової -- ця логіка вже перевірена і не потребує змін.

Що нове: семантична оцінка тепер гібридна -- комбінує
    (а) сиру текстову cosine similarity SBERT-векторів (як у курсовій)
    (б) схожість у навченому tower-просторі (Hybrid Two-Tower, текст+граф)
у пропорції 70/30, як і в курсовій роботі, що зберігає порівнянність
формул між роботами.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from data_processing import parse_skills


def skills_gap_analysis(cv_row, vac_row,
                         cv_text_vec, vac_text_vec,
                         cv_tower_vec, vac_tower_vec,
                         cv_skills_col='skills', vac_skills_col='text_features'):

    cv_skills = parse_skills(cv_row[cv_skills_col])
    vac_skills = parse_skills(vac_row[vac_skills_col])

    cv_set, vac_set = set(cv_skills), set(vac_skills)
    missing = sorted(vac_set - cv_set)
    matching = sorted(vac_set & cv_set)
    extra = sorted(cv_set - vac_set)
    match_pct = round(len(matching) / len(vac_set) * 100, 1) if vac_set else 0.0

    raw_cosine = float(cosine_similarity(
        cv_text_vec.reshape(1, -1), vac_text_vec.reshape(1, -1)
    )[0][0])
    tower_score = float(np.dot(cv_tower_vec, vac_tower_vec))
    tower_norm = (tower_score + 1) / 2
    semantic_score = round((0.7 * raw_cosine + 0.3 * tower_norm) * 100, 1)

    if semantic_score >= 75:
        match_level, emoji = "Висока", "🟢"
    elif semantic_score >= 50:
        match_level, emoji = "Середня", "🟡"
    else:
        match_level, emoji = "Низька", "🔴"

    person_exp = cv_row.get('years_experience', np.nan)
    required_exp = vac_row.get('experience_level_years', np.nan)
    exp_status = None
    exp_gap = None
    if person_exp is not None and required_exp is not None and not (
            np.isnan(person_exp) or np.isnan(required_exp)):
        exp_gap = round(required_exp - person_exp, 1)
        if exp_gap <= 0:
            exp_status = f"✅ Достатньо досвіду ({person_exp:.1f} р. з {required_exp:.1f} потрібних)"
        elif exp_gap <= 2:
            exp_status = f"🟡 Майже готовий (бракує ~{exp_gap} р.)"
        else:
            exp_status = f"🔴 Потрібно ще ~{exp_gap} р."

    return {
        'vacancy_title': vac_row.get('title'),
        'company': vac_row.get('company_name'),
        'semantic_score': semantic_score,
        'match_level': match_level,
        'match_emoji': emoji,
        'matching_skills': matching,
        'missing_skills': missing,
        'extra_skills': extra,
        'skills_match_pct': match_pct,
        'experience_gap': exp_gap,
        'experience_status': exp_status,
    }
