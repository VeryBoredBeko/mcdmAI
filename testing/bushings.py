import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- Настройки ----------------
CSV_PATH = "../static/links_materials_with_brand_names.csv"
REF_BRAND = None          # например "6061-T6": изолиния пройдёт через него; None -> медиана индекса
APPLY_CONSTRAINTS = False  # жёсткие ограничения задачи usable_as_links_terminal_flanges
DENSITY_UNIT = "г/см³"    # ограничение density <= 7900 подразумевает кг/м³; если в CSV г/см³, поменяйте
# -------------------------------------------

df = pd.read_csv(CSV_PATH, sep=";")

if APPLY_CONSTRAINTS:
    mask = (
        (df["tensile_strength_mpa"] >= 250)
        & (df["density"] <= 7.9)
        & (df["young_modulus_gpa"] >= 65)
        & (df["fatigue_limit_mpa"] >= 120)
        & (df["elongation_percent"] >= 5)
        & (df["impact_toughness_jcm2"] >= 20)
        & (df["thermal_resistance_c"] >= 100)
    )
    df = df[mask]
df = df.reset_index(drop=True)  # нужно, чтобы density[i] в подписях совпадало с i
if df.empty:
    raise SystemExit("После фильтрации не осталось материалов")

density = df["density"]
tensile_strength = df["tensile_strength_mpa"]

# Индекс Эшби для лёгкой жёсткой пластины (фланец): M = E^(1/3) / rho
ashby_index = tensile_strength / density

# Изолиния через опорный материал
if REF_BRAND is not None:
    M_ref = ashby_index[df["brand"] == REF_BRAND].iloc[0]
else:
    M_ref = np.median(ashby_index)

above = ashby_index >= M_ref  # выше/левее изолинии = лучше по индексу

# ---------------- График ----------------
fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(
    density, tensile_strength, c=ashby_index, cmap="viridis", s=80,
    edgecolors=np.where(above, "red", "k"), linewidths=np.where(above, 2.0, 0.6), alpha=0.85,
)
fig.colorbar(sc, ax=ax, label="Индекс Эшби ($E^{1/3} / \\rho$)")

for i, txt in enumerate(df["brand"]):
    ax.annotate(txt, (density[i], tensile_strength[i]), xytext=(8, -4),
                textcoords="offset points", fontsize=9, weight="bold", color="navy")

x_min, x_max = density.min() * 0.8, density.max() * 1.2
ax.set_xlim(x_min, x_max)
ax.set_ylim(tensile_strength.min() * 0.7, tensile_strength.max() * 1.3)
ax.set_xscale("log")
ax.set_yscale("log")

rho_line = np.logspace(np.log10(x_min), np.log10(x_max), 100)
E_line = (M_ref) * rho_line  # в log-log прямая с наклоном 3
ax.plot(rho_line, E_line, "r--", linewidth=1.5,
        label=f"Изолиния $M = E^{{1/3}}/\\rho = {M_ref:.4g}$ (наклон 3)")

ax.set_xlabel(f"Плотность, {DENSITY_UNIT} [log]", fontsize=11)
ax.set_ylabel("Модуль Юнга, ГПа [log]", fontsize=11)
ax.set_title("Диаграмма Эшби: жёсткая лёгкая пластина (концевой фланец)", fontsize=13, weight="bold")
ax.grid(True, which="both", ls="--", alpha=0.5)
ax.legend()
fig.tight_layout()
fig.savefig("ashby_flange.png", dpi=200)
plt.show()

# ---------------- Материалы выше изолинии ----------------
top = (df.assign(ashby_index=ashby_index)[above]
         .sort_values("ashby_index", ascending=False)
         [["brand", "density", "young_modulus_gpa", "ashby_index"]])
print(f"Выше изолинии (M >= {M_ref:.4g}): {len(top)} из {len(df)}")
print(top.to_string(index=False))