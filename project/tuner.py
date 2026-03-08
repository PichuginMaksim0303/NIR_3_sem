"""Скрипт подбора гиперпараметров для B‑сплайна.

Этот модуль выполняет полный перебор указанных диапазонов параметров
B‑сплайна и оценивает каждую комбинацию с использованием hold‑out
или k‑fold валидации. Добавлена поддержка ограничения времени
выполнения и логирования ошибок. Результаты сохраняются в CSV.
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd

from project.methods.bspline import BSplineSurfaceModel
from project.utils.io import load_ply_vertices
from project.evaluation.validation import run_holdout_validation, run_kfold_validation


def _parse_list(val: str, cast):
    """Преобразовать строку с запятыми в список значений указанного типа."""
    return [cast(x.strip()) for x in val.split(",") if x.strip()]


def main() -> None:
    """Точка входа для скрипта подбора гиперпараметров.

    Скрипт перебирает все комбинации параметров, заданные через
    аргументы командной строки, и проводит валидацию. Результаты
    сохраняются в CSV, а топ конфигурации выводятся в консоль.
    """
    p = argparse.ArgumentParser(description="Подбор гиперпараметров для B‑сплайна")
    p.add_argument("in_path", type=str, help="Путь к входному .ply файлу")
    p.add_argument("--out_dir", type=str, default="out_tuning", help="Каталог для результатов")
    p.add_argument("--nx", type=str, default="24,30,36", help="Список nx через запятую")
    p.add_argument("--ny", type=str, default="24,30,36", help="Список ny через запятую")
    p.add_argument("--kx", type=str, default="3", help="Список kx через запятую")
    p.add_argument("--ky", type=str, default="3", help="Список ky через запятую")
    p.add_argument(
        "--lam",
        type=str,
        default="1e-4,3e-4,1e-3,3e-3,1e-2",
        help="Список λ через запятую",
    )
    p.add_argument(
        "--reg",
        type=str,
        default="identity,laplacian",
        help="Список регуляризаторов через запятую",
    )
    p.add_argument(
        "--knots",
        type=str,
        default="uniform,quantile",
        help="Список типов узлов через запятую",
    )
    p.add_argument(
        "--robust",
        type=str,
        default="True,False",
        help="Список значений robust через запятую (True,False)",
    )
    p.add_argument(
        "--density",
        type=str,
        default="True,False",
        help="Список значений density через запятую (True,False)",
    )
    p.add_argument(
        "--cv",
        type=str,
        default="holdout",
        choices=["holdout", "kfold"],
        help="Стратегия валидации",
    )
    p.add_argument("--folds", type=int, default=5, help="Число фолдов для k‑fold")
    p.add_argument("--test_size", type=float, default=0.2, help="Размер тестовой выборки для hold‑out")
    p.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    p.add_argument(
        "--max_runtime_sec",
        type=float,
        default=0.0,
        help="Максимальное время работы в секундах (0 = без ограничения)",
    )
    args = p.parse_args()

    in_path = Path(args.in_path)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {in_path}")

    # Загрузка данных один раз
    pts = load_ply_vertices(str(in_path))
    XY = pts[:, :2]
    z = pts[:, 2]

    # Разбор списков параметров
    grid: Dict[str, Iterable[Any]] = {
        "nx": _parse_list(args.nx, int),
        "ny": _parse_list(args.ny, int),
        "kx": _parse_list(args.kx, int),
        "ky": _parse_list(args.ky, int),
        "lam": _parse_list(args.lam, float),
        "reg": [s.strip() for s in args.reg.split(",") if s.strip()],
        "knots": [s.strip() for s in args.knots.split(",") if s.strip()],
        "robust": [s.strip().lower() == "true" for s in args.robust.split(",") if s.strip()],
        "density": [s.strip().lower() == "true" for s in args.density.split(",") if s.strip()],
    }
    combos = list(itertools.product(*grid.values()))
    print(f"[info] Всего конфигураций: {len(combos)}")

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    start_time = time.perf_counter()
    for i, combo in enumerate(combos, 1):
        params = dict(zip(grid.keys(), combo))
        cfg_name = "_".join(f"{k}{v}" for k, v in params.items())
        print(f"[{i}/{len(combos)}] {cfg_name}")
        # Проверяем ограничение по времени
        if args.max_runtime_sec > 0 and (time.perf_counter() - start_time) > args.max_runtime_sec:
            print("[warn] Достигнут лимит времени, прекращаем перебор оставшихся конфигураций")
            break
        try:
            # Проверяем валидность степеней vs числа контрольных точек
            if params["nx"] <= params["kx"] or params["ny"] <= params["ky"]:
                raise ValueError("nx > kx и ny > ky обязательны")
            model_config = dict(
                nx=params["nx"],
                ny=params["ny"],
                kx=params["kx"],
                ky=params["ky"],
                lam=params["lam"],
                reg=params["reg"],
                knots=params["knots"],
                robust=params["robust"],
                density=params["density"],
            )
            # Выбор стратегии валидации
            if args.cv == "holdout":
                df = run_holdout_validation(
                    BSplineSurfaceModel,
                    XY,
                    z,
                    model_config,
                    test_size=args.test_size,
                    random_state=args.seed,
                )
            else:
                df = run_kfold_validation(
                    BSplineSurfaceModel,
                    XY,
                    z,
                    model_config,
                    n_splits=args.folds,
                    random_state=args.seed,
                )
            # Усредняем метрики по фолдам, если k‑fold
            res = df.mean(numeric_only=True).to_dict()
            res.update({k: v for k, v in params.items()})
            res["ok"] = True
        except Exception as e:
            err_msg = str(e)
            res = {k: v for k, v in params.items()}
            res["ok"] = False
            res["error"] = err_msg
            errors.append(f"{cfg_name}: {err_msg}")
            print(f"[warn] Сбой конфигурации: {cfg_name} ({err_msg})")
        results.append(res)
    # Сохраняем результаты
    df_all = pd.DataFrame(results)
    csv_path = out_root / "tuning_results.csv"
    df_all.to_csv(csv_path, index=False)
    print(f"[info] Сохранено: {csv_path}")
    # Пишем ошибки в файл
    if errors:
        err_path = out_root / "tuning_errors.log"
        with open(err_path, "w", encoding="utf-8") as f:
            for err in errors:
                f.write(err + "\n")
        print(f"[info] Ошибки записаны: {err_path}")
    # Выводим топ‑конфигурации по RMSE и R2
    df_ok = df_all[df_all.get("ok", False) == True].copy()
    if not df_ok.empty:
        def show_top(metric: str, ascending: bool) -> None:
            if metric in df_ok.columns:
                top = df_ok.sort_values(by=[metric, "fit_time"], ascending=[ascending, True]).head(5)
                print("\n" + "=" * 60)
                print(f"TOP‑5 по {metric} ({'минимум' if ascending else 'максимум'}):")
                cols = [
                    "nx",
                    "ny",
                    "kx",
                    "ky",
                    "lam",
                    "reg",
                    "knots",
                    "robust",
                    "density",
                    metric,
                    "fit_time",
                ]
                print(top[cols].to_string(index=False))
        show_top("RMSE", ascending=True)
        show_top("R2", ascending=False)


if __name__ == "__main__":
    main()