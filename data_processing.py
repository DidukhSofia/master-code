
# """
# data_processing.py
# ========================
# Завантаження, очищення та нормалізація даних CV/вакансій.

# Єдине джерело правил нормалізації для всього пайплайна:
#     - normalize_skill / parse_skills  -- навички (граф навичок, гібридні
#       вектори, skills-gap і препроцесинг "бачать" однакові токени)
#     - normalize_title                 -- назви посад (граф переходів,
#       графові вектори, пошук траєкторій)

# Токенізація навичок відбувається за роздільниками переліку (кома, крапка
# з комою, вертикальна риска, новий рядок), а не за пробілами -- тому
# багатослівні навички ("machine learning", "spring boot") зберігаються
# цілими. Мінімальна довжина токена -- 3 символи, з винятком для
# загальновживаних коротких назв технологій (SHORT_SKILLS: c, r, go, ai...).
# """

# import re
# import numpy as np
# import pandas as pd
# from dataclasses import dataclass
# from typing import Optional

# from config import DataConfig


# SKILL_SEP_RE = re.compile(r'\s*[,;|\n]+\s*')
# _WS_RE = re.compile(r'\s+')
# # Крапку свідомо не знімаємо на початку (".net"), лише в кінці
# _EDGE_PUNCT = ' \t:;!?()[]{}"\'«»`*•·-–—/\\'

# # Короткі (<3 символів) назви навичок, які є значущими в IT-домені і не
# # повинні відкидатися загальним обмеженням довжини.
# SHORT_SKILLS = frozenset({
#     'c', 'r', 'go', 'ai', 'ml', 'qa', 'ux', 'ui', 'bi', 'js', 'ts',
#     'c#', 'f#', 'vb', 'os', 'ci', 'cd', 'db', 'ar', 'vr', '3d', 'hr', 'pm',
# })

# MIN_SKILL_LEN = 3
# MAX_SKILL_LEN = 40


# def _is_missing(x):
#     return x is None or (isinstance(x, float) and np.isnan(x))


# def normalize_skill(raw, min_len=MIN_SKILL_LEN, max_len=MAX_SKILL_LEN):
#     """Одна сира назва навички -> нормалізований токен або None (шум)."""
#     if _is_missing(raw):
#         return None
#     s = SKILL_SEP_RE.sub(' ', str(raw))          # кома всередині назви не стане роздільником
#     s = _WS_RE.sub(' ', s).strip().lower()
#     s = s.strip(_EDGE_PUNCT).rstrip('.').strip()

#     if not s or s.isdigit() or not any(ch.isalnum() for ch in s):
#         return None
#     if s in SHORT_SKILLS:
#         return s
#     if min_len <= len(s) < max_len:
#         return s
#     return None


# def parse_skills(text, min_len=MIN_SKILL_LEN, max_len=MAX_SKILL_LEN):
#     """Текстове поле переліку навичок -> відсортований список унікальних токенів."""
#     if _is_missing(text):
#         return []
#     tokens = {normalize_skill(t, min_len, max_len) for t in SKILL_SEP_RE.split(str(text))}
#     tokens.discard(None)
#     return sorted(tokens)


# def join_skills(skills, max_chars=1000):
#     """
#     Склеює навички в рядок ', '-переліку, обрізаючи за ЦІЛИМИ навичками
#     (а не посимвольно), щоб остання навичка не розривалась посередині.
#     """
#     out, length = [], 0
#     for s in skills:
#         add = len(s) + (2 if out else 0)
#         if length + add > max_chars:
#             break
#         out.append(s)
#         length += add
#     return ', '.join(out)


# def normalize_title(title):
#     """Назва посади -> нижній регістр, без зайвих пробілів; None для порожніх."""
#     if _is_missing(title):
#         return None
#     s = _WS_RE.sub(' ', str(title)).strip().lower()
#     return s or None


# def deduplicate_vacancies(df_vac: pd.DataFrame, vac_embeddings: np.ndarray,
#                            subset=('title', 'company_name', 'experience_level')):
#     """
#     Запобіжна дедуплікація. Основне злиття дублікатів (з об'єднанням
#     навичок) виконується в build_processed_data.py ДО обчислення
#     ембедингів, тож тут зазвичай нічого не видаляється.
#     """
#     dup_mask = df_vac.duplicated(subset=list(subset), keep='first')
#     keep_idx = np.where(~dup_mask)[0]

#     df_clean = df_vac.iloc[keep_idx].reset_index(drop=True)
#     emb_clean = vac_embeddings[keep_idx]

#     print(f"Дедуплікація вакансій: {dup_mask.sum():,} видалено, "
#           f"{len(df_clean):,} залишилось")
#     return df_clean, emb_clean


# @dataclass
# class DataBundle:
#     """Контейнер з усіма даними, готовими для подальших етапів пайплайна."""
#     df_cv: pd.DataFrame
#     df_vac: pd.DataFrame
#     cv_embeddings: np.ndarray
#     vac_embeddings: np.ndarray
#     df_experience: Optional[pd.DataFrame] = None

#     @property
#     def has_experience_history(self) -> bool:
#         return self.df_experience is not None


# def load_data(cfg: DataConfig) -> DataBundle:
#     print("Завантаження даних...")
#     df_cv = pd.read_csv(cfg.cv_csv)
#     df_vac = pd.read_csv(cfg.vac_csv)
#     cv_embeddings = np.load(cfg.cv_embeddings_npy)
#     vac_embeddings = np.load(cfg.vac_embeddings_npy)

#     print(f"   CV: {df_cv.shape}, embeddings {cv_embeddings.shape}")
#     print(f"   Vacancies: {df_vac.shape}, embeddings {vac_embeddings.shape}")

#     if len(df_cv) != len(cv_embeddings) or len(df_vac) != len(vac_embeddings):
#         raise ValueError("Кількість рядків CSV не збігається з кількістю ембедингів -- "
#                          "перезапустіть build_processed_data.py")

#     df_vac, vac_embeddings = deduplicate_vacancies(df_vac, vac_embeddings)

#     df_experience = None
#     try:
#         df_experience = pd.read_csv(cfg.experience_csv)
#         print(f"   Знайдено таблицю історії посад: {df_experience.shape}")
#     except FileNotFoundError:
#         print("   Таблиця історії посад не знайдена -- граф переходів "
#               "буде побудовано наближено (fallback), на основі вакансій.")

#     return DataBundle(
#         df_cv=df_cv, df_vac=df_vac,
#         cv_embeddings=cv_embeddings, vac_embeddings=vac_embeddings,
#         df_experience=df_experience,
#     )


# if __name__ == "__main__":
#     cfg = DataConfig()
#     bundle = load_data(cfg)
#     print(bundle.df_cv.head(2))
#     print(bundle.df_vac.head(2))



"""
data_processing.py
========================
Завантаження, очищення та нормалізація даних CV/вакансій.

Єдине джерело правил нормалізації для всього пайплайна:
    - normalize_skill / parse_skills  -- навички (граф навичок, гібридні
      вектори, skills-gap і препроцесинг "бачать" однакові токени)
    - normalize_title                 -- назви посад (граф переходів,
      графові вектори, пошук траєкторій)

Токенізація навичок відбувається за роздільниками переліку (кома, крапка
з комою, вертикальна риска, новий рядок), а не за пробілами -- тому
багатослівні навички ("machine learning", "spring boot") зберігаються
цілими. Мінімальна довжина токена -- 3 символи, з винятком для
загальновживаних коротких назв технологій (SHORT_SKILLS: c, r, go, ai...).
"""

import re
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional

from config import DataConfig


SKILL_SEP_RE = re.compile(r'\s*[,;|\n]+\s*')
_WS_RE = re.compile(r'\s+')
# Крапку свідомо не знімаємо на початку (".net"), лише в кінці
_EDGE_PUNCT = ' \t:;!?()[]{}"\'«»`*•·-–—/\\'

# Короткі (<3 символів) назви навичок, які є значущими в IT-домені і не
# повинні відкидатися загальним обмеженням довжини.
SHORT_SKILLS = frozenset({
    'c', 'r', 'go', 'ai', 'ml', 'qa', 'ux', 'ui', 'bi', 'js', 'ts',
    'c#', 'f#', 'vb', 'os', 'ci', 'cd', 'db', 'ar', 'vr', '3d', 'hr', 'pm',
})

MIN_SKILL_LEN = 3
MAX_SKILL_LEN = 40


def _is_missing(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def normalize_skill(raw, min_len=MIN_SKILL_LEN, max_len=MAX_SKILL_LEN):
    """Одна сира назва навички -> нормалізований токен або None (шум)."""
    if _is_missing(raw):
        return None
    s = SKILL_SEP_RE.sub(' ', str(raw))          # кома всередині назви не стане роздільником
    s = _WS_RE.sub(' ', s).strip().lower()
    s = s.strip(_EDGE_PUNCT).rstrip('.').strip()

    if not s or s.isdigit() or not any(ch.isalnum() for ch in s):
        return None
    if s in SHORT_SKILLS:
        return s
    if min_len <= len(s) < max_len:
        return s
    return None


def parse_skills(text, min_len=MIN_SKILL_LEN, max_len=MAX_SKILL_LEN):
    """Текстове поле переліку навичок -> відсортований список унікальних токенів."""
    if _is_missing(text):
        return []
    tokens = {normalize_skill(t, min_len, max_len) for t in SKILL_SEP_RE.split(str(text))}
    tokens.discard(None)
    return sorted(tokens)


def join_skills(skills, max_chars=1000):
    """
    Склеює навички в рядок ', '-переліку, обрізаючи за ЦІЛИМИ навичками
    (а не посимвольно), щоб остання навичка не розривалась посередині.
    """
    out, length = [], 0
    for s in skills:
        add = len(s) + (2 if out else 0)
        if length + add > max_chars:
            break
        out.append(s)
        length += add
    return ', '.join(out)


# Скорочення в назвах посад, які означають те саме, що й повна форма.
# Без цього "sr. database administrator" і "senior database administrator"
# стають двома різними вершинами графа переходів.
_TITLE_PUNCT_RE = re.compile(r'[,;:!?()\[\]{}"\'«»|*•·–—_-]')
_TITLE_DOT_RE = re.compile(r'\.(?=\s|$)')           # крапка в кінці слова ("sr.")
_TITLE_LEVEL_NUM_RE = re.compile(r'\s+(?:i{1,3}|iv|[1-4])$')  # "developer ii" -> "developer"
TITLE_SYNONYMS = [
    (r'\b(?:sr|snr)\b', 'senior'),
    (r'\b(?:jr|jnr)\b', 'junior'),
    (r'\bmgr\b', 'manager'),
    (r'\beng\b', 'engineer'),
    (r'\bdev\s+ops\b', 'devops'),
    (r'\bdev\b', 'developer'),
    (r'\bsw\b', 'software'),
    (r'\bdba\b', 'database administrator'),
    (r'\bsys\s*admin\b', 'system administrator'),
    (r'\badmin\b', 'administrator'),
    (r'\bassoc\b', 'associate'),
    (r'\basst\b', 'assistant'),
    (r'\bfront\s+end\b', 'frontend'),
    (r'\bback\s+end\b', 'backend'),
    (r'\bfull\s+stack\b', 'fullstack'),
]
_TITLE_SYNONYMS_RE = [(re.compile(p), r) for p, r in TITLE_SYNONYMS]


def normalize_title(title):
    """
    Назва посади -> єдина нормалізована форма; None для порожніх.
    Нижній регістр, без розділових знаків, скорочення замінено повними
    словами (sr -> senior, dba -> database administrator, ...),
    числовий рівень у кінці прибрано ("developer ii" -> "developer").
    Функція спільна для графа посад, графових векторів, траєкторій і
    оцінювання, тому назви скрізь збігаються.
    """
    if _is_missing(title):
        return None
    s = str(title).lower().replace('&', ' and ')
    s = _TITLE_PUNCT_RE.sub(' ', s)
    s = _TITLE_DOT_RE.sub(' ', s)
    s = _WS_RE.sub(' ', s).strip()
    for pattern, repl in _TITLE_SYNONYMS_RE:
        s = pattern.sub(repl, s)
    s = _TITLE_LEVEL_NUM_RE.sub('', s)
    s = _WS_RE.sub(' ', s).strip()
    return s or None


def deduplicate_vacancies(df_vac: pd.DataFrame, vac_embeddings: np.ndarray,
                           subset=('title', 'company_name', 'experience_level')):
    """
    Запобіжна дедуплікація. Основне злиття дублікатів (з об'єднанням
    навичок) виконується в build_processed_data.py ДО обчислення
    ембедингів, тож тут зазвичай нічого не видаляється.
    """
    dup_mask = df_vac.duplicated(subset=list(subset), keep='first')
    keep_idx = np.where(~dup_mask)[0]

    df_clean = df_vac.iloc[keep_idx].reset_index(drop=True)
    emb_clean = vac_embeddings[keep_idx]

    print(f"Дедуплікація вакансій: {dup_mask.sum():,} видалено, "
          f"{len(df_clean):,} залишилось")
    return df_clean, emb_clean


@dataclass
class DataBundle:
    """Контейнер з усіма даними, готовими для подальших етапів пайплайна."""
    df_cv: pd.DataFrame
    df_vac: pd.DataFrame
    cv_embeddings: np.ndarray
    vac_embeddings: np.ndarray
    df_experience: Optional[pd.DataFrame] = None

    @property
    def has_experience_history(self) -> bool:
        return self.df_experience is not None


def load_data(cfg: DataConfig) -> DataBundle:
    print("Завантаження даних...")
    df_cv = pd.read_csv(cfg.cv_csv)
    df_vac = pd.read_csv(cfg.vac_csv)
    cv_embeddings = np.load(cfg.cv_embeddings_npy)
    vac_embeddings = np.load(cfg.vac_embeddings_npy)

    print(f"   CV: {df_cv.shape}, embeddings {cv_embeddings.shape}")
    print(f"   Vacancies: {df_vac.shape}, embeddings {vac_embeddings.shape}")

    if len(df_cv) != len(cv_embeddings) or len(df_vac) != len(vac_embeddings):
        raise ValueError("Кількість рядків CSV не збігається з кількістю ембедингів -- "
                         "перезапустіть build_processed_data.py")

    df_vac, vac_embeddings = deduplicate_vacancies(df_vac, vac_embeddings)

    df_experience = None
    try:
        df_experience = pd.read_csv(cfg.experience_csv)
        print(f"   Знайдено таблицю історії посад: {df_experience.shape}")
    except FileNotFoundError:
        print("   Таблиця історії посад не знайдена -- граф переходів "
              "буде побудовано наближено (fallback), на основі вакансій.")

    return DataBundle(
        df_cv=df_cv, df_vac=df_vac,
        cv_embeddings=cv_embeddings, vac_embeddings=vac_embeddings,
        df_experience=df_experience,
    )


if __name__ == "__main__":
    cfg = DataConfig()
    bundle = load_data(cfg)
    print(bundle.df_cv.head(2))
    print(bundle.df_vac.head(2))