import os
import re
import pandas as pd
from scipy.stats import spearmanr

# =====================================================================
# 1. РЕГУЛЯРНОЕ ВЫРАЖЕНИЕ И ПОИСК ФАЙЛОВ
# =====================================================================
# Регулярка: начало с "topsis_full_results_", затем 1+ цифра (\d+), конец на ".csv"
FILE_REGEX = r"^topsis_full_results_\d+\_upd.csv$"
TARGET_DIR = "."  # Текущая папка (или укажите путь)

# Имя целевой колонки для анализа (работает и с 'Rank', и с 'TOPSIS_Score (C*)')
TARGET_COL = "Rank"  # или 'TOPSIS_Score (C*)'
INDEX_COL = "no"  # Используем 'no' как первичный ключ/индекс


def get_sorted_matching_files(directory, pattern_regex):
    """Находит все файлы по регулярному выражению и сортирует их по ЧИСЛУ в названии."""
    all_files = os.listdir(directory)
    matching_files = [f for f in all_files if re.match(pattern_regex, f)]

    # Сортировка по числовому значению внутри файла (чтобы 2 шло перед 10)
    matching_files.sort(
        key=lambda fname: int(re.search(r"\d+", fname).group())
    )

    return [os.path.join(directory, f) for f in matching_files]


# =====================================================================
# 2. ЗАГРУЗКА И СВЕДЕНИЕ ДАННЫХ
# =====================================================================


def load_and_align_data(file_paths, target_col="Rank", index_col="no"):
    combined_df = pd.DataFrame()

    print(f"Найдено файлов: {len(file_paths)}")
    print(f"Загрузка колонки '{target_col}' из файлов:")

    for file_path in file_paths:
        filename = os.path.basename(file_path)

        # Считываем CSV, используя 'no' в качестве индекса
        df = pd.read_csv(file_path)

        if index_col in df.columns:
            df = df.set_index(index_col)

        if target_col not in df.columns:
            print(
                f"  [!] Пропущен '{filename}': колонка '{target_col}' не найдена."
            )
            continue

        print(f"  [✓] Прочитан: {filename}")
        # Записываем столбец под коротким именем файла без .csv
        clean_name = filename.replace(".csv", "")
        combined_df[clean_name] = df[target_col]

    combined_df = combined_df.dropna()
    return combined_df


# =====================================================================
# 3. ОСНОВНОЙ БЛОК ВЫЧИСЛЕНИЯ КОРРЕЛЯЦИИ
# =====================================================================
if __name__ == "__main__":
    # Получаем список нужных файлов по регулярному выражению
    files = get_sorted_matching_files(TARGET_DIR, FILE_REGEX)

    if not files:
        print(
            f"Файлы, соответствующие шаблону '{FILE_REGEX}', не найдены в директории '{TARGET_DIR}'"
        )
    else:
        # Загрузка данных
        data_df = load_and_align_data(
            files, target_col=TARGET_COL, index_col=INDEX_COL
        )

        # Расчет попарной матрицы Спирмена
        cols = data_df.columns
        corr_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
        p_val_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)

        for col1 in cols:
            for col2 in cols:
                rho, p_val = spearmanr(data_df[col1], data_df[col2])
                corr_matrix.loc[col1, col2] = rho
                p_val_matrix.loc[col1, col2] = p_val

        # Вывод
        print("\n" + "=" * 65)
        print(f"МАТРИЦА КОРРЕЛЯЦИИ СПИРМЕНА (По параметру: {TARGET_COL})")
        print("=" * 65)
        print(corr_matrix.round(4))

        # Сохранение в CSV
        corr_matrix.to_csv(
            "spearman_matrix_numbered_files.csv", encoding="utf-8-sig"
        )
        print(
            "\n[✓] Результат сохранен в 'spearman_matrix_numbered_files.csv'"
        )