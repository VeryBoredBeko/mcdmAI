import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Загрузка вашего датасета (замените 'materials_dataset.csv' на ваш файл)
# Ожидается, что в файле есть колонки: 'Name', 'Density', 'YoungModulus', 'TensileStrength'
df = pd.read_csv("../static/links_materials_with_brand_names.csv", sep=";")

# Выделяем нужные характеристики для графика «Индекс жёсткости балки» (Beam stiffness index)
density = df["density"]  # г/см³
young_modulus = df["young_modulus_gpa"]  # ГПа

# Расчет индекса Эшби для изгибаемой балки: M = E^(1/2) / rho
ashby_index = np.sqrt(young_modulus) / density

# 2. Построение графиков Эшби
plt.figure(figsize=(10, 7))

# Логарифмические оси — классический стандарт диаграмм Эшби
plt.scatter(
    density,
    young_modulus,
    c=ashby_index,
    cmap="viridis",
    s=80,
    edgecolors="k",
    alpha=0.8,
)
plt.colorbar(label="Индекс Эшби (Жёсткость балки: $E^{1/2} / \\rho$)")

# 3. Выделение и подпись материалов на графе
for i, txt in enumerate(df["brand"]):
    # Подписываем все точки или только лидеров из вашего топ-5
    plt.annotate(
        txt,
        (density[i], young_modulus[i]),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=9,
        weight="bold",
        color="navy",
    )

# Автоматическое определение минимальных и максимальных значений с запасом для динамики
plt.xlim(density.min() * 0.8, density.max() * 1.2)
plt.ylim(young_modulus.min() * 0.7, young_modulus.max() * 1.3)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Плотность ( Density ), г/см³ [log scale]", fontsize=11)
plt.ylabel("Модуль Юнга ( Young's Modulus ), ГПа [log scale]", fontsize=11)
plt.title(
    "Диаграмма Эшби: Индекс жёсткости балки для звена манипулятора",
    fontsize=13,
    weight="bold",
)
plt.grid(True, which="both", ls="--", alpha=0.5)

# Построение изолинии индекса жёсткости балки M = E^(1/2) / rho
rho_line = np.logspace(np.log10(density.min() * 0.8), np.log10(density.max() * 1.2), 100)

# Проводим линию через эталонный материал (например, 6061-T6 или средний уровень)
M_ref = np.median(ashby_index)
E_line = (M_ref ** 2) * (rho_line ** 2)  # В log-log это прямая с наклоном 2

plt.plot(rho_line, E_line, 'r--', linewidth=1.5, label=f'Изолиния $M = E^{{1/2}}/\\rho = {M_ref:.2f}$ (наклон 2)')
plt.legend()

plt.tight_layout()
plt.show()

