import pandas as pd
import numpy as np


def generate_robot_materials_dataset(samples=1000):
    data = []

    # Справочники
    part_types = ["Звено манипулятора", "Захват (Gripper)", "Рама/Основание", "Шестерня"]
    complexities = ["Низкая", "Средняя", "Высокая"]
    environments = ["Стандарт", "Агрессивная (Химия/Соль)", "Высокие температуры"]

    for _ in range(samples):
        # 1. Генерируем входные признаки (Features)
        p_type = np.random.choice(part_types)
        comp = np.random.choice(complexities)
        env = np.random.choice(environments)
        budget = np.random.uniform(10, 500)  # $/кг

        # 2. Логика определения базовых весов (Label Logic)
        # Инициализируем базовые веса
        w_strength, w_cost, w_density, w_corrosion, w_elasticity = 1.0, 1.0, 1.0, 1.0, 1.0

        # Правило: Звено должно быть легким и жестким
        if p_type == "Звено манипулятора":
            w_density += 2.5
            w_elasticity += 1.5

        # Правило: Шестерня должна быть прочной и износостойкой
        elif p_type == "Шестерня":
            w_strength += 3.0
            w_cost -= 0.5  # Для шестерни точность важнее цены

        # Правило: Рама должна быть дешевой и массивной
        elif p_type == "Рама/Основание":
            w_cost += 2.0
            w_density -= 0.5

            # Влияние среды
        if env == "Агрессивная (Химия/Соль)":
            w_corrosion += 4.0
        elif env == "Высокие температуры":
            w_strength += 1.5  # Термостойкость часто коррелирует с прочностью в базах

        # Влияние бюджета (чем меньше бюджет, тем выше вес цены)
        if budget < 50:
            w_cost += 3.0

        # 3. Добавляем "Белый шум" (чтобы ИИ не просто выучил IF-ELSE)
        noise = np.random.normal(0, 0.2, 5)
        weights = np.array([w_strength, w_cost, w_density, w_corrosion, w_elasticity]) + noise
        weights = np.clip(weights, 0.01, 10)  # Исключаем отрицательные значения

        # 4. Нормировка (Сумма весов должна быть равна 1.0)
        weights /= weights.sum()

        data.append({
            "part_type": p_type,
            "complexity": comp,
            "environment": env,
            "budget_limit": budget,
            "w_strength": weights[0],
            "w_cost": weights[1],
            "w_density": weights[2],
            "w_corrosion": weights[3],
            "w_elasticity": weights[4]
        })

    return pd.DataFrame(data)


# Генерация и сохранение
df = generate_robot_materials_dataset(1500)
df.to_csv("robot_materials_training_data.csv", index=False)