"""
Загрузчик конфигурации тест-кейсов из config.yaml + жесткие ограничения.

Использование:
    cfg = load_target_config("usable_as_links_terminal_flanges")
    cfg.test_cases            # {case_id: {criterion: weight}}
    cfg.is_benefit            # np.ndarray[bool], порядок = cfg.criteria
    cfg.impacts               # ['+', '-', ...]
    cfg.get_weights("1")
    cfg.get_constraints("1")  # hard constraints кейса (с учетом целевых)

    x, report = apply_constraints(x, cfg.get_constraints("1"))
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).with_name("config.yaml")
_TOL = 1e-6
_DIRECTIONS = {"max": True, "min": False}
_BOUNDS = ("min", "max")
_CASE_RESERVED = "constraints"  # служебный ключ внутри кейса (не критерий)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Падает на дублирующихся ключах (иначе PyYAML молча оставляет последний,
    и кейс/таргет с повторным ID пропадает)."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ValueError(
                    f"{CONFIG_PATH.name}, строка {key_node.start_mark.line + 1}: "
                    f"дублирующийся ключ {key!r}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class TargetConfig:
    target_col: str
    criteria: list
    is_benefit: np.ndarray
    impacts: list
    test_cases: dict
    constraints: dict = field(default_factory=dict)       # общие для таргета
    case_constraints: dict = field(default_factory=dict)  # {case_id: итоговые}

    def get_weights(self, case_id) -> list:
        """Веса кейса в порядке criteria (для topsis)."""
        return [self.test_cases[str(case_id)][c] for c in self.criteria]

    def get_constraints(self, case_id=None) -> dict:
        """Жесткие ограничения: общие для таргета + переопределения кейса.
        Без case_id возвращает только общие ограничения таргета."""
        if case_id is None:
            return dict(self.constraints)
        return dict(self.case_constraints[str(case_id)])


def _read(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_UniqueKeyLoader) or {}


def list_targets(path=CONFIG_PATH) -> list:
    return list(_read(path))


def _parse_constraints(raw, where: str) -> dict:
    """{column: {min: x, max: y}} -> проверенный словарь тех же данных."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: constraints должен быть словарем "
                         f"'колонка: {{min: ..., max: ...}}'")
    parsed = {}
    for col, bounds in raw.items():
        if not isinstance(bounds, dict) or not bounds:
            raise ValueError(f"{where}: {col}: ожидается {{min: ..., max: ...}}")
        unknown = set(bounds) - set(_BOUNDS)
        if unknown:
            raise ValueError(f"{where}: {col}: неизвестные поля {sorted(unknown)}, "
                             f"допустимы 'min' и 'max'")
        for name, value in bounds.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{where}: {col}.{name} = {value!r}, ожидается число")
        if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]:
            raise ValueError(f"{where}: {col}: min ({bounds['min']}) > max ({bounds['max']})")
        parsed[col] = {k: float(v) for k, v in bounds.items()}
    return parsed


def load_target_config(target_col: str, path=CONFIG_PATH) -> TargetConfig:
    all_cfg = _read(path)
    if target_col not in all_cfg:
        raise KeyError(f"Таргет {target_col!r} не найден в {Path(path).name}. "
                       f"Доступны: {list(all_cfg)}")
    section = all_cfg[target_col]

    # --- requirements ---
    requirements = section.get("requirements")
    if not requirements:
        raise ValueError(f"[{target_col}] отсутствует блок requirements")
    criteria = list(requirements)
    is_benefit = []
    for crit, direction in requirements.items():
        key = str(direction).strip().lower()
        if key not in _DIRECTIONS:
            raise ValueError(f"[{target_col}] {crit}: направление {direction!r}, "
                             f"допустимо 'max' или 'min'")
        is_benefit.append(_DIRECTIONS[key])

    # --- constraints (общие для таргета) ---
    constraints = _parse_constraints(section.get("constraints"),
                                     f"[{target_col}] constraints")

    # --- test_cases ---
    raw_cases = section.get("test_cases")
    if not raw_cases:
        raise ValueError(f"[{target_col}] отсутствует блок test_cases")
    normalize = bool(section.get("normalize_weights", False))

    test_cases = {}
    case_constraints = {}
    for cid, weights in raw_cases.items():
        cid = str(cid)
        weights = dict(weights)
        # служебный ключ constraints вынимаем до проверки критериев
        own = _parse_constraints(weights.pop(_CASE_RESERVED, None),
                                 f"[{target_col}] кейс {cid} constraints")

        diff = set(criteria).symmetric_difference(weights)
        if diff:
            raise ValueError(f"[{target_col}] кейс {cid}: критерии не совпадают "
                             f"с requirements: {sorted(diff)}")
        if any(w < 0 for w in weights.values()):
            raise ValueError(f"[{target_col}] кейс {cid}: отрицательные веса недопустимы")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError(f"[{target_col}] кейс {cid}: сумма весов равна нулю")
        if normalize:
            weights = {k: v / total for k, v in weights.items()}
        elif abs(total - 1.0) > _TOL:
            raise ValueError(f"[{target_col}] кейс {cid}: сумма весов = {total:.4f}, "
                             f"ожидается 1.0 (или normalize_weights: true)")
        test_cases[cid] = {c: float(weights[c]) for c in criteria}
        # ограничение кейса на колонку полностью заменяет общее для этой колонки
        case_constraints[cid] = {**constraints, **own}

    return TargetConfig(
        target_col=target_col,
        criteria=criteria,
        is_benefit=np.array(is_benefit, dtype=bool),
        impacts=['+' if b else '-' for b in is_benefit],
        test_cases=test_cases,
        constraints=constraints,
        case_constraints=case_constraints,
    )


def apply_constraints(df, constraints: dict, allow_empty: bool = False,
                      verbose: bool = True):
    """Отсеивает строки DataFrame, нарушающие жесткие ограничения.

    Границы включительные (min <= значение <= max). Значение NaN не проходит
    ограничение. Индекс строк сохраняется, так что материалы остаются
    идентифицируемыми. Колонки ограничений могут не входить в критерии TOPSIS,
    но должны присутствовать в df.

    Возвращает (отфильтрованный df, отчет):
        {"total": N, "kept": K, "removed": N-K,
         "failed_by_constraint": {колонка: сколько строк ее нарушили}}
    Если ничего не осталось, бросает ValueError (если не allow_empty).
    """
    if not constraints:
        return df, {"total": len(df), "kept": len(df), "removed": 0,
                    "failed_by_constraint": {}}

    missing = [c for c in constraints if c not in df.columns]
    if missing:
        raise KeyError(f"Колонки ограничений отсутствуют в данных: {missing}")

    keep = np.ones(len(df), dtype=bool)
    failed = {}
    for col, bounds in constraints.items():
        values = df[col]
        ok = np.array(values.notna(), dtype=bool)  # копия, не read-only view
        try:
            if "min" in bounds:
                ok = ok & np.asarray(values >= bounds["min"], dtype=bool)
            if "max" in bounds:
                ok = ok & np.asarray(values <= bounds["max"], dtype=bool)
        except TypeError as e:
            raise ValueError(f"Колонка {col!r} не числовая, ограничение "
                             f"{bounds} неприменимо") from e
        failed[col] = int((~ok).sum())
        keep &= ok

    result = df[keep]
    report = {"total": len(df), "kept": int(keep.sum()),
              "removed": int((~keep).sum()), "failed_by_constraint": failed}

    if verbose:
        print(f"Hard constraints: осталось {report['kept']} из {report['total']} "
              f"(отсеяно {report['removed']})")
        for col, n in failed.items():
            print(f"  {col} {constraints[col]}: нарушили {n}")

    if report["kept"] == 0 and not allow_empty:
        raise ValueError("Ни один материал не прошел жесткие ограничения "
                         f"({constraints}). Смягчите границы.")
    return result, report