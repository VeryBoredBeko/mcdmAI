import os
import re
import pandas as pd
from scipy.stats import spearmanr

FILE_REGEX = re.compile(r"^topsis_full_results_usable_as_links_frame_(TC\d\w*)\.csv$")
TARGET_DIR = "."
TARGET_COL = "Rank"  # или 'TOPSIS_Score (C*)'
INDEX_COL = "no"


def get_sorted_matching_files(directory, pattern):
    """Возвращает [(номер, путь)], отсортированные по номеру кадра."""
    matches = []
    for f in os.listdir(directory):
        m = pattern.match(f)
        if m:
            matches.append((m.group(1), os.path.join(directory, f)))
    return sorted(matches)


def load_and_align_data(files, target_col, index_col):
    series = {}
    print(f"Найдено файлов: {len(files)}")
    for num, path in files:
        name = os.path.basename(path)
        df = pd.read_csv(path)  # при необходимости: sep=";"

        missing = [c for c in (index_col, target_col) if c not in df.columns]
        if missing:
            print(f"  [!] Пропущен '{name}': нет колонок {missing}")
            continue
        if df[index_col].duplicated().any():
            print(f"  [!] Пропущен '{name}': дубликаты в '{index_col}'")
            continue

        series[f"frame_{num}"] = pd.to_numeric(
            df.set_index(index_col)[target_col], errors="coerce"
        )
        print(f"  [✓] Прочитан: {name}")

    if not series:
        return pd.DataFrame()

    # inner-join по индексу: остаются только объекты, присутствующие во всех файлах
    return pd.concat(series, axis=1, join="inner").dropna()


if __name__ == "__main__":
    files = get_sorted_matching_files(TARGET_DIR, FILE_REGEX)
    if not files:
        raise SystemExit(f"Файлы по шаблону '{FILE_REGEX.pattern}' не найдены в '{TARGET_DIR}'")

    data_df = load_and_align_data(files, TARGET_COL, INDEX_COL)
    if data_df.shape[1] < 2 or data_df.empty:
        raise SystemExit("Недостаточно данных: нужно минимум 2 файла с общими строками.")

    print(f"Общих объектов во всех файлах: {len(data_df)}")

    corr_matrix = data_df.corr(method="spearman")

    cols = data_df.columns
    p_val_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for i, c1 in enumerate(cols):
        for c2 in cols[i:]:
            p = spearmanr(data_df[c1], data_df[c2])[1] if c1 != c2 else 0.0
            p_val_matrix.loc[c1, c2] = p_val_matrix.loc[c2, c1] = p

    print("\n" + "=" * 65)
    print(f"МАТРИЦА КОРРЕЛЯЦИИ СПИРМЕНА (параметр: {TARGET_COL})")
    print("=" * 65)
    print(corr_matrix.round(4).to_string())

    corr_matrix.to_csv(os.path.join(TARGET_DIR, "spearman_matrix_numbered_files.csv"), encoding="utf-8-sig")
    # p_val_matrix.to_csv(os.path.join(TARGET_DIR, "spearman_pvalues_numbered_files.csv"), encoding="utf-8-sig")
    print("\n[✓] Сохранено: spearman_matrix_numbered_files.csv, spearman_pvalues_numbered_files.csv")