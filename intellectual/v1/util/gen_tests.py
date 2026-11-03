"""Генерация тест-кейсов весов для проверки устойчивости ранжирования TOPSIS.

Для каждого базового сценария создаются:
  base   - исходные веса
  up     - топ-3 критерия сценария x1.20, остальные без изменений, нормировка
  down   - топ-3 критерия сценария x0.80, остальные без изменений, нормировка
  swap   - веса двух главных критериев меняются местами
  noiseK - мультипликативный шум U(0.85, 1.15) на все веса, нормировка (seed фиксирован)

Все наборы нормированы на сумму ровно 1.0000 (4 знака после запятой).
"""
import random

CRITERIA = [
    "tensile_strength_mpa", "young_modulus_gpa", "fatigue_limit_mpa",
    "elongation_percent", "poissons_ratio", "impact_toughness_jcm2",
    "breaking_stress_mpa", "flexural_strength_mpa", "density",
    "torsional_strength_mpa", "thermal_resistance_c", "thermal_conductivity_wt_mK",
]

N_NOISE = 3
SEED = 42


def w(**kw):
    return [kw[c] for c in CRITERIA]


BASES = {
    # Нейтральная точка отсчёта: равные веса
    "EQ": ("Равные веса (нейтральная точка отсчёта)", [1 / 12] * 12),
    # Исходные сценарии (экстремальные)
    "TC1": ("Динамичное звено, акцент на лёгкость (density 0.38)", w(
        tensile_strength_mpa=0.080, young_modulus_gpa=0.220, fatigue_limit_mpa=0.080,
        elongation_percent=0.020, poissons_ratio=0.010, impact_toughness_jcm2=0.030,
        breaking_stress_mpa=0.040, flexural_strength_mpa=0.050, density=0.380,
        torsional_strength_mpa=0.040, thermal_resistance_c=0.025,
        thermal_conductivity_wt_mK=0.025)),
    "TC2": ("Силовое звено, комплексная прочность", w(
        tensile_strength_mpa=0.220, young_modulus_gpa=0.180, fatigue_limit_mpa=0.080,
        elongation_percent=0.020, poissons_ratio=0.010, impact_toughness_jcm2=0.040,
        breaking_stress_mpa=0.120, flexural_strength_mpa=0.120, density=0.080,
        torsional_strength_mpa=0.080, thermal_resistance_c=0.025,
        thermal_conductivity_wt_mK=0.025)),
    "TC3": ("Ударно-нагруженное звено (impact 0.30)", w(
        tensile_strength_mpa=0.100, young_modulus_gpa=0.060, fatigue_limit_mpa=0.120,
        elongation_percent=0.120, poissons_ratio=0.010, impact_toughness_jcm2=0.300,
        breaking_stress_mpa=0.040, flexural_strength_mpa=0.050, density=0.100,
        torsional_strength_mpa=0.050, thermal_resistance_c=0.025,
        thermal_conductivity_wt_mK=0.025)),
    "TC4": ("Термонагруженное звено (thermal 0.36 + 0.25)", w(
        tensile_strength_mpa=0.060, young_modulus_gpa=0.050, fatigue_limit_mpa=0.040,
        elongation_percent=0.015, poissons_ratio=0.010, impact_toughness_jcm2=0.020,
        breaking_stress_mpa=0.040, flexural_strength_mpa=0.040, density=0.080,
        torsional_strength_mpa=0.035, thermal_resistance_c=0.360,
        thermal_conductivity_wt_mK=0.250)),
    # Умеренные версии (доминирующий критерий ~0.20-0.25)
    "TC1M": ("Динамичное звено, умеренный акцент на лёгкость (density 0.22)", w(
        tensile_strength_mpa=0.090, young_modulus_gpa=0.150, fatigue_limit_mpa=0.090,
        elongation_percent=0.040, poissons_ratio=0.030, impact_toughness_jcm2=0.060,
        breaking_stress_mpa=0.070, flexural_strength_mpa=0.080, density=0.220,
        torsional_strength_mpa=0.070, thermal_resistance_c=0.050,
        thermal_conductivity_wt_mK=0.050)),
    "TC4M": ("Термонагруженное звено, умеренный акцент (thermal 0.20 + 0.15)", w(
        tensile_strength_mpa=0.090, young_modulus_gpa=0.080, fatigue_limit_mpa=0.070,
        elongation_percent=0.040, poissons_ratio=0.030, impact_toughness_jcm2=0.050,
        breaking_stress_mpa=0.070, flexural_strength_mpa=0.070, density=0.100,
        torsional_strength_mpa=0.050, thermal_resistance_c=0.200,
        thermal_conductivity_wt_mK=0.150)),
}


def normalize(vals):
    """Нормировка на сумму 1 с округлением до 4 знаков.
    Остаток округления раздаётся шагами по 0.0001 критериям с наибольшей потерей при округлении."""
    s = sum(vals)
    raw = [v / s for v in vals]
    out = [round(v, 4) for v in raw]
    steps = round((1.0 - sum(out)) * 10000)
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - out[i]) * (1 if steps > 0 else -1), reverse=True)
    for i in order[:abs(steps)]:
        out[i] = round(out[i] + (0.0001 if steps > 0 else -0.0001), 4)
    return out


def variants(base, only_noise=False):
    base = normalize(base)
    order = sorted(range(12), key=lambda i: -base[i])
    top3, top2 = order[:3], order[:2]

    res = {"base": base}
    if only_noise:
        rng = random.Random(SEED)
        for n in range(1, N_NOISE + 1):
            res[f"noise{n}"] = normalize([x * rng.uniform(0.85, 1.15) for x in base])
        return res
    for tag, k in (("up", 1.20), ("down", 0.80)):
        v = list(base)
        for i in top3:
            v[i] *= k
        res[tag] = normalize(v)

    v = list(base)
    v[top2[0]], v[top2[1]] = v[top2[1]], v[top2[0]]
    res["swap"] = normalize(v)

    rng = random.Random(SEED)
    for n in range(1, N_NOISE + 1):
        res[f"noise{n}"] = normalize([x * rng.uniform(0.85, 1.15) for x in base])
    return res


def main():
    lines = [
        "# Тест-кейсы весов для проверки устойчивости TOPSIS",
        "# Группы: EQ - нейтральная точка; TC1-TC4 - исходные сценарии;",
        "# TC1M, TC4M - умеренные версии. Суффиксы: base, up, down, swap, noise1..N.",
        "# Корреляцию Спирмена считать внутри группы (между вариантами одного сценария).",
        "test_cases:",
    ]
    total = 0
    for name, (descr, base) in BASES.items():
        for tag, vals in variants(base, only_noise=(name == "EQ")).items():
            assert abs(sum(vals) - 1.0) < 1e-9, (name, tag, sum(vals))
            lines.append(f"  # {name}/{tag}: {descr}")
            lines.append(f'  "{name}_{tag}":')
            for c, v in zip(CRITERIA, vals):
                lines.append(f"    {c}: {v:.4f}")
            lines.append("")
            total += 1
    with open("test_cases_stability.yaml", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Сгенерировано наборов: {total}")


if __name__ == "__main__":
    main()