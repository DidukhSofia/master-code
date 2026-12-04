
"""
build_processed_data.py
========================
Одноразовий препроцесинг сирих даних у формат, який очікує пайплайн
(config.DataConfig / data_processing.load_data):

    archive/YYYY-MM/*.json        (щоденні знімки вакансій, justjoin.it)
    archive-2/0X_*.csv            (резюме/навички/досвід кандидатів)
        ↓
    processed_vacancies.csv       (одна унікальна вакансія на рядок)
    processed_cv_data.csv         (один кандидат на рядок)
    processed_experience.csv      (хронологія посад -- для реального Position Graph)
    skill_frequencies.csv         (частоти навичок -- перевірка закону Ципфа)
    cv_embeddings.npy             (SBERT, 384-dim)
    vacancy_embeddings.npy        (SBERT, 384-dim)

Етапи:
    1. Вакансії: агрегація денних знімків за id (об'єднання навичок),
       потім злиття дублікатів за (назва, компанія, рівень) -- теж з
       об'єднанням навичок, ДО обчислення ембедингів.
    2. Кандидати: нормалізація навичок, розбір дат, хронологія посад,
       поточна посада, тривалість досвіду.
    3. Текстові описи для SBERT (англійські мітки полів, без імен).

Запуск: python build_processed_data.py
"""

import glob
import json
import re
from collections import Counter
from datetime import date, datetime

import numpy as np
import pandas as pd
from dateutil import parser as dateparser

from data_processing import normalize_skill, normalize_title, parse_skills, join_skills

TODAY = date.today()
DATE_DEFAULT = datetime(2000, 1, 1)
MIN_VALID_DATE = date(1960, 1, 1)   # дати поза [MIN_VALID_DATE, TODAY] вважаються помилкою розбору

# Порядок важливий: спершу однозначні формати (з 4-значним роком чи
# текстовим місяцем), потім двозначний рік (MM/YY), і лише насамкінець
# нечіткий парсинг довільного тексту.
DATE_FORMATS = (
    '%m/%d/%Y', '%m/%d/%y', '%Y/%m/%d',
    '%B %Y', '%b %Y', '%B, %Y', '%b, %Y',
    '%m/%Y', '%m-%Y', '%Y/%m', '%Y-%m',
    '%m/%y', '%m-%y',
    '%Y',
)
_INVALID_MONTH_00 = re.compile(r'^(\d{4})/00$')

# Евристична відповідність рівня досвіду мінімальній кількості років --
# у сирих даних немає явного числа років на вакансію, лише текстовий рівень.
# Невідомі рівні отримують значення 'mid' і позначаються experience_level_imputed=True.
LEVEL_YEARS = {'junior': 1.0, 'mid': 3.0, 'middle': 3.0, 'senior': 6.0}
DEFAULT_LEVEL = 'mid'

MAX_YEARS_EXPERIENCE = 45
TEXT_TRUNCATE = 1000  # символів, обрізання за цілими навичками


def parse_flex_date(raw):
    """Розбирає дати у форматах MM/YYYY, MM/YY, YYYY/MM, YYYY, 'June 2015', 'Present' тощо."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == 'nan':
        return None
    if s.lower() in ('present', 'current', 'now', 'till date', 'to date', 'till now'):
        return TODAY

    s = _INVALID_MONTH_00.sub(r'\1/01', s)

    parsed = None
    for fmt in DATE_FORMATS:
        try:
            parsed = datetime.strptime(s, fmt).date()
            break
        except ValueError:
            continue

    if parsed is None:
        try:
            parsed = dateparser.parse(s, default=DATE_DEFAULT, fuzzy=True).date()
        except (ValueError, OverflowError, TypeError):
            return None

    # Нечіткий розбір може "знайти" дату в довільному тексті -- відсікаємо нереалістичні
    if not (MIN_VALID_DATE <= parsed <= TODAY):
        return None
    return parsed


def _normalize_skill_set(raw_skills):
    out = set()
    for s in raw_skills or []:
        name = s.get('name') if isinstance(s, dict) else s
        token = normalize_skill(name)
        if token:
            out.add(token)
    return out


# ──────────────────────────────────────────────────────────────────────
# 1. Вакансії
# ──────────────────────────────────────────────────────────────────────
def build_vacancies():
    files = sorted(glob.glob('archive/**/*.json', recursive=True))
    print(f"Знайдено {len(files)} денних знімків вакансій")

    # Етап 1: агрегація знімків за id
    vac = {}
    n_records = 0
    for i, fp in enumerate(files, 1):
        with open(fp, encoding='utf-8') as f:
            day_records = json.load(f)
        for rec in day_records:
            n_records += 1
            vid = rec.get('id')
            if not vid:
                continue
            skills = _normalize_skill_set(rec.get('skills'))
            if vid not in vac:
                vac[vid] = {
                    'vacancy_id': vid,
                    'title': str(rec.get('title', '') or '').strip(),
                    'company_name': str(rec.get('company_name', '') or '').strip(),
                    'experience_level': str(rec.get('experience_level', '') or '').strip().lower(),
                    'city': rec.get('city', '') or '',
                    'country_code': rec.get('country_code', '') or '',
                    'remote': bool(rec.get('remote', False)),
                    'skills': skills,
                }
            else:
                vac[vid]['skills'] |= skills
        if i % 100 == 0 or i == len(files):
            print(f"   ...{i}/{len(files)} файлів, {len(vac):,} унікальних id")

    # Етап 2: злиття дублікатів за змістовним ключем (назва, компанія, рівень)
    merged = {}
    for v in vac.values():
        key = (normalize_title(v['title']) or '', v['company_name'].lower(), v['experience_level'])
        if key not in merged:
            merged[key] = dict(v, skills=set(v['skills']), n_ids=1)
        else:
            m = merged[key]
            m['skills'] |= v['skills']
            m['remote'] = m['remote'] or v['remote']
            m['n_ids'] += 1

    print(f"   Записів у знімках: {n_records:,} -> унікальних id: {len(vac):,} "
          f"-> після злиття за (назва, компанія, рівень): {len(merged):,}")

    rows = []
    for v in merged.values():
        level = v['experience_level']
        imputed = level not in LEVEL_YEARS
        rows.append({
            'vacancy_id': v['vacancy_id'],
            'title': v['title'],
            'company_name': v['company_name'],
            'experience_level': level,
            'experience_level_years': LEVEL_YEARS[DEFAULT_LEVEL if imputed else level],
            'experience_level_imputed': imputed,
            'city': v['city'],
            'country_code': v['country_code'],
            'remote': v['remote'],
            'n_source_ids': v['n_ids'],
            'text_features': join_skills(sorted(v['skills']), TEXT_TRUNCATE),
            'skills_count': len(v['skills']),
        })

    df_vac = pd.DataFrame(rows)
    before = len(df_vac)
    df_vac = df_vac[
        (df_vac['text_features'].str.len() > 0) & (df_vac['title'].str.len() > 0)
    ].reset_index(drop=True)
    print(f"   Відкинуто неповних (без назви чи навичок): {before - len(df_vac):,}")
    print(f"   Рівень відновлено за замовчуванням ('{DEFAULT_LEVEL}'): "
          f"{int(df_vac['experience_level_imputed'].sum()):,}")
    print(f"processed_vacancies: {df_vac.shape}")
    return df_vac


# ──────────────────────────────────────────────────────────────────────
# 2. Кандидати та хронологія посад
# ──────────────────────────────────────────────────────────────────────
def build_cv_and_experience():
    people = pd.read_csv('archive-2/01_people.csv', dtype={'person_id': int})
    skills = pd.read_csv('archive-2/05_person_skills.csv', dtype={'person_id': int})
    experience = pd.read_csv('archive-2/04_experience.csv', dtype={'person_id': int})

    # ── Навички: нормалізація тією ж функцією, що й у решті пайплайна ──
    skills['skill_norm'] = skills['skill'].map(normalize_skill)
    skills = skills.dropna(subset=['skill_norm'])
    skills = skills.drop_duplicates(subset=['person_id', 'skill_norm'])
    skills_agg = (
        skills.groupby('person_id')['skill_norm']
        .apply(lambda s: join_skills(sorted(set(s)), TEXT_TRUNCATE))
        .rename('skills')
        .reset_index()
    )

    # ── Хронологія посад ──
    experience['title'] = experience['title'].map(
        lambda t: None if pd.isna(t) or not str(t).strip() else str(t).strip()
    )
    experience = experience.dropna(subset=['title']).copy()
    experience['start_parsed'] = pd.to_datetime(experience['start_date'].apply(parse_flex_date))
    experience['end_parsed'] = pd.to_datetime(experience['end_date'].apply(parse_flex_date))
    n_before = len(experience)
    experience = experience.dropna(subset=['start_parsed']).reset_index(drop=True)
    print(f"   Посад без розпізнаної дати початку відкинуто: {n_before - len(experience):,}")

    # Ефективна дата завершення: відсутня -> дата початку; не раніше за початок
    experience['end_eff'] = experience['end_parsed'].fillna(experience['start_parsed'])
    experience['end_eff'] = experience[['end_eff', 'start_parsed']].max(axis=1)

    experience = experience.sort_values(
        ['person_id', 'start_parsed', 'end_eff'], kind='stable'
    ).reset_index(drop=True)

    exp_stats = experience.groupby('person_id').agg(
        min_start=('start_parsed', 'min'),
        max_end=('end_eff', 'max'),
        positions_count=('title', 'count'),
    )
    exp_stats['years_experience'] = (
        (exp_stats['max_end'] - exp_stats['min_start']).dt.days.clip(lower=0) / 365.25
    ).clip(upper=MAX_YEARS_EXPERIENCE)
    exp_stats = exp_stats.reset_index()

    # Поточна посада = остання в хронології
    current = (
        experience.groupby('person_id').tail(1)[['person_id', 'title']]
        .rename(columns={'title': 'current_title'})
    )

    loc = (
        experience.dropna(subset=['location'])
        .drop_duplicates(subset=['person_id'])[['person_id', 'location']]
    ) if 'location' in experience.columns else pd.DataFrame(columns=['person_id', 'location'])

    # Ім'я кандидата свідомо не використовується (шум для текстової моделі)
    df_cv = people[['person_id']].drop_duplicates()
    df_cv = df_cv.merge(skills_agg, on='person_id', how='inner')
    df_cv = df_cv.merge(current, on='person_id', how='left')
    df_cv = df_cv.merge(exp_stats[['person_id', 'positions_count', 'years_experience']],
                         on='person_id', how='left')
    df_cv = df_cv.merge(loc, on='person_id', how='left')
    # Невідомий досвід лишається NaN (а не 0) -- skills_gap коректно це обробляє
    df_cv['positions_count'] = df_cv['positions_count'].fillna(0).astype(int)
    df_cv = df_cv[df_cv['skills'].str.len() > 0].reset_index(drop=True)
    df_cv = df_cv[['person_id', 'current_title', 'skills', 'years_experience',
                   'positions_count', 'location']]
    print(f"   Кандидатів без історії посад (досвід невідомий): "
          f"{int(df_cv['years_experience'].isna().sum()):,}")
    print(f"processed_cv_data: {df_cv.shape}")

    df_experience = pd.DataFrame({
        'person_id': experience['person_id'],
        'title': experience['title'],
        'start_date': experience['start_parsed'].dt.strftime('%Y-%m-%d'),
        'end_date': experience['end_parsed'].dt.strftime('%Y-%m-%d'),
    })
    print(f"processed_experience: {df_experience.shape}")

    return df_cv, df_experience


# ──────────────────────────────────────────────────────────────────────
# 3. Частотний аналіз навичок (обґрунтування обмеження словника)
# ──────────────────────────────────────────────────────────────────────
def skill_frequency_report(df_cv, df_vac, top_n=600, fit_ranks=1000,
                           out_path='skill_frequencies.csv'):
    """
    Документні частоти навичок + оцінка показника закону Ципфа
    f(r) ∝ r^(-s) лінійною регресією в log-log масштабі, та частка
    згадок, яку покривають top_n найчастіших навичок.
    """
    freq = Counter()
    for text in pd.concat([df_cv['skills'], df_vac['text_features']]).fillna(''):
        freq.update(parse_skills(text))

    df = pd.DataFrame(freq.most_common(), columns=['skill', 'doc_freq'])
    df['rank'] = np.arange(1, len(df) + 1)
    df.to_csv(out_path, index=False)

    n_fit = min(fit_ranks, len(df))
    if n_fit >= 2:
        slope, _ = np.polyfit(np.log(df['rank'][:n_fit]), np.log(df['doc_freq'][:n_fit]), 1)
        coverage = df['doc_freq'][:top_n].sum() / df['doc_freq'].sum()
        print(f"\nЧастотний аналіз: {len(df):,} унікальних навичок")
        print(f"   Оцінка показника Ципфа (перші {n_fit} рангів): s = {-slope:.3f}")
        print(f"   Топ-{top_n} навичок покривають {coverage * 100:.1f}% усіх згадок")
    return df


# ──────────────────────────────────────────────────────────────────────
# 4. Текстові описи та SBERT
# ──────────────────────────────────────────────────────────────────────
def cv_text(row):
    title = row.get('current_title')
    prefix = f"Title: {title}. " if isinstance(title, str) and title else ""
    return f"{prefix}Skills: {row['skills']}"


def vacancy_text(row):
    level = row['experience_level'] if row['experience_level'] else 'unspecified'
    return f"Title: {row['title']}. Level: {level}. Skills: {row['text_features']}"


def build_embeddings(df_cv, df_vac):
    from sentence_transformers import SentenceTransformer
    import torch

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"SBERT ({device})...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

    cv_texts = df_cv.apply(cv_text, axis=1).tolist()
    vac_texts = df_vac.apply(vacancy_text, axis=1).tolist()
    print(f"   Приклад CV:      {cv_texts[0][:120]}")
    print(f"   Приклад вакансії: {vac_texts[0][:120]}")

    cv_emb = model.encode(cv_texts, batch_size=128, show_progress_bar=True,
                           convert_to_numpy=True)
    vac_emb = model.encode(vac_texts, batch_size=128, show_progress_bar=True,
                            convert_to_numpy=True)
    return cv_emb.astype(np.float32), vac_emb.astype(np.float32)


def main():
    df_vac = build_vacancies()
    df_cv, df_experience = build_cv_and_experience()

    df_cv.to_csv('processed_cv_data.csv', index=False)
    df_vac.to_csv('processed_vacancies.csv', index=False)
    df_experience.to_csv('processed_experience.csv', index=False)

    skill_frequency_report(df_cv, df_vac)

    cv_emb, vac_emb = build_embeddings(df_cv, df_vac)
    np.save('cv_embeddings.npy', cv_emb)
    np.save('vacancy_embeddings.npy', vac_emb)

    print("\nГотово:")
    print(f"   processed_cv_data.csv        {df_cv.shape}")
    print(f"   processed_vacancies.csv      {df_vac.shape}")
    print(f"   processed_experience.csv     {df_experience.shape}")
    print(f"   cv_embeddings.npy            {cv_emb.shape}")
    print(f"   vacancy_embeddings.npy       {vac_emb.shape}")


if __name__ == "__main__":
    main()