"""Командный интерфейс для восстановления поверхности.

Этот скрипт служит точкой входа для восстановления поверхности
из облака точек в формате ``.ply``. Он поддерживает несколько
методов (B‑сплайн, RBF, полиномиальная регрессия, MLP, Gaussian
Process) и позволяет управлять гиперпараметрами через параметры
командной строки. Результаты (метрики, конфигурация, сетки) сохраняются
в указанную директорию.

Пример использования::

    python -m project.main --in data/dc_5.ply --method bspline \
        --nx 30 --ny 30 --kx 3 --ky 3 --lambda 1e-3 --reg identity \
        --knots uniform --grid 200 --out_dir out --mesh --export_obj

"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Type

import numpy as np

from project.utils.io import load_ply_vertices
from project.methods.bspline import BSplineSurfaceModel
from project.methods.rbf_method import RBFSurfaceModel
from project.methods.poly_method import PolynomialSurfaceModel
from project.methods.nn_method import MLPSurfaceModel
from project.methods.kriging_method import KrigingSurfaceModel
from project.export.ply_export import save_point_cloud_ply, save_mesh_ply
from project.export.mesh_export import grid_to_mesh, compute_normals_from_grid
from project.export.obj_export import save_mesh_obj


def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки."""
    p = argparse.ArgumentParser(
        description="Восстановление поверхности с использованием B‑сплайнов и альтернативных методов",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--in", dest="inp", type=str, help="Входной .ply файл (координаты x,y,z)")
    p.add_argument(
        "--method",
        type=str,
        default="bspline",
        choices=["bspline", "rbf", "poly", "mlp", "gp"],
        help="Выбор метода восстановления",
    )
    # Параметры B‑сплайна
    p.add_argument("--nx", type=int, default=30, help="Число контрольных точек по x (nx > kx)")
    p.add_argument("--ny", type=int, default=30, help="Число контрольных точек по y (ny > ky)")
    p.add_argument(
        "--kx", type=int, default=3, choices=[2, 3, 4], help="Степень сплайна по x"
    )
    p.add_argument(
        "--ky", type=int, default=3, choices=[2, 3, 4], help="Степень сплайна по y"
    )
    p.add_argument(
        "--lambda", dest="lam", type=float, default=1e-3, help="Коэффициент регуляризации (λ)"
    )
    p.add_argument(
        "--reg",
        type=str,
        default="identity",
        choices=["identity", "laplacian"],
        help="Тип регуляризатора",
    )
    p.add_argument(
        "--knots",
        type=str,
        default="uniform",
        choices=["uniform", "quantile"],
        help="Стратегия размещения узлов",
    )
    p.add_argument(
        "--robust", action="store_true", help="Включить робастный режим IRLS (только для B‑сплайна)"
    )
    p.add_argument(
        "--density", action="store_true", help="Использовать плотностные веса kNN (только для B‑сплайна)"
    )
    # Параметры RBF
    p.add_argument(
        "--smoothing", type=float, default=0.0, help="Параметр сглаживания для RBF"
    )
    p.add_argument(
        "--rbf_kernel", type=str, default="thin_plate_spline", help="Тип RBF ядра"
    )
    p.add_argument(
        "--epsilon", type=float, default=0.0, help="Параметр формы для RBF (0 = авто)"
    )
    # Параметры полинома
    p.add_argument("--degree", type=int, default=2, help="Степень полинома для Polynomial")
    # Параметры MLP
    p.add_argument(
        "--hidden",
        type=str,
        default="100",
        help="Размеры скрытых слоёв для MLP (через запятую)",
    )
    p.add_argument(
        "--activation",
        type=str,
        default="relu",
        help="Функция активации для MLP",
    )
    p.add_argument(
        "--alpha", type=float, default=1e-4, help="L2 регуляризация для MLP"
    )
    p.add_argument(
        "--max_iter", type=int, default=300, help="Максимальное число итераций для MLP"
    )
    # Параметры Gaussian Process
    p.add_argument(
        "--length_scale",
        type=float,
        default=1.0,
        help="Начальный параметр длины шкалы для Gaussian Process",
    )
    p.add_argument(
        "--noise_level",
        type=float,
        default=0.0,
        help="Уровень шума (nugget) для Gaussian Process",
    )
    # Общие
    p.add_argument(
        "--grid", type=int, default=200, help="Разрешение регулярной сетки для визуализации"
    )
    p.add_argument(
        "--out_dir", type=str, default="out", help="Директория для сохранения результатов"
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Начальное значение генератора случайных чисел (только MLP)"
    )
    p.add_argument(
        "--mesh", action="store_true", help="Экспортировать также треугольную сетку"
    )
    p.add_argument(
        "--export_obj",
        action="store_true",
        help="Экспортировать треугольную сетку в формате OBJ (требует --mesh)",
    )
    return p.parse_args()


def main() -> None:
    """Основная функция запуска восстановления поверхности."""
    args = parse_args()
    # Проверяем наличие входного файла
    if args.inp is None:
        print(
            "Использование: python -m project.main --in путь/к/файлу.ply "
            "[--method bspline|rbf|poly|mlp|gp] [опции]",
            file=sys.stderr,
        )
        sys.exit(2)
    if not os.path.exists(args.inp):
        raise FileNotFoundError(f"Входной файл не найден: {args.inp}")
    # Создаем выходную директорию
    os.makedirs(args.out_dir, exist_ok=True)
    # Загружаем данные
    print(f"[info] Загружаем {args.inp}...", file=sys.stderr)
    pts = load_ply_vertices(args.inp)
    XY = pts[:, :2]
    z = pts[:, 2]
    # Выбираем класс модели
    method_map: Dict[str, Type] = {
        "bspline": BSplineSurfaceModel,
        "rbf": RBFSurfaceModel,
        "poly": PolynomialSurfaceModel,
        "mlp": MLPSurfaceModel,
        "gp": KrigingSurfaceModel,
    }
    method_key = args.method.lower()
    if method_key not in method_map:
        raise ValueError(f"Неизвестный метод: {args.method}")
    ModelCls = method_map[method_key]
    # Собираем параметры модели
    config: Dict[str, any] = {}
    if ModelCls is BSplineSurfaceModel:
        if args.nx <= args.kx or args.ny <= args.ky:
            raise ValueError("Для B‑сплайнов nx > kx и ny > ky должны быть выполнены.")
        config = dict(
            nx=args.nx,
            ny=args.ny,
            kx=args.kx,
            ky=args.ky,
            lam=args.lam,
            reg=args.reg,
            knots=args.knots,
            robust=args.robust,
            density=args.density,
        )
    elif ModelCls is RBFSurfaceModel:
        config = dict(
            smoothing=args.smoothing,
            kernel=args.rbf_kernel,
            epsilon=None if args.epsilon == 0.0 else args.epsilon,
        )
    elif ModelCls is PolynomialSurfaceModel:
        config = dict(degree=args.degree)
    elif ModelCls is MLPSurfaceModel:
        hidden = tuple(int(s.strip()) for s in args.hidden.split(",") if s.strip())
        config = dict(
            hidden_layer_sizes=hidden,
            activation=args.activation,
            alpha=args.alpha,
            max_iter=args.max_iter,
            random_state=args.seed,
        )
    elif ModelCls is KrigingSurfaceModel:
        config = dict(length_scale=args.length_scale, noise_level=args.noise_level)
    # Обучаем модель
    print(f"[info] Обучение {method_key}...", file=sys.stderr)
    t0 = time.perf_counter()
    model = ModelCls(**config)
    model.fit(XY, z)
    fit_time = time.perf_counter() - t0
    # Получаем метрики
    metrics: Dict[str, any] = {}
    if hasattr(model, "metrics"):
        # Конвертируем в Python‑типы для сериализации
        metrics = {k: float(v) if isinstance(v, (int, float)) else v for k, v in model.metrics.items()}
    # Сэмплируем регулярную сетку
    grid_size = max(int(args.grid), 50)
    try:
        Xg, Yg, Zg = model.sample_grid(
            grid=grid_size,
            bounds=(
                float(np.min(XY[:, 0])),
                float(np.max(XY[:, 0])),
                float(np.min(XY[:, 1])),
                float(np.max(XY[:, 1])),
            ),
        )
    except Exception:
        Xg, Yg, Zg = model.sample_grid(grid=grid_size)
    # Сохраняем сетку точек
    grid_ply_path = os.path.join(args.out_dir, "surface_grid.ply")
    save_point_cloud_ply(grid_ply_path, Xg, Yg, Zg)
    # Сохраняем метрики и параметры
    metrics_dict: Dict[str, any] = {
        "method": model.get_name() if hasattr(model, "get_name") else method_key,
        **{f"param_{k}": v for k, v in config.items()},
        **metrics,
        "fit_time": fit_time,
    }
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, ensure_ascii=False, indent=2)
    # Сохраняем конфигурацию запуска
    run_config = {
        "input": args.inp,
        "method": method_key,
        "parameters": config,
        "grid": args.grid,
        "mesh": args.mesh,
        "export_obj": args.export_obj,
    }
    with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
    # При необходимости экспортируем mesh
    if args.mesh:
        vertices, faces = grid_to_mesh(Xg, Yg, Zg)
        normals = compute_normals_from_grid(Xg, Yg, Zg)
        mesh_ply_path = os.path.join(args.out_dir, "surface_mesh.ply")
        save_mesh_ply(mesh_ply_path, vertices, faces, normals)
        # Экспорт OBJ, если требуется
        if args.export_obj:
            mesh_obj_path = os.path.join(args.out_dir, "surface_mesh.obj")
            save_mesh_obj(mesh_obj_path, vertices, faces, normals)
    # Вывод сводки
    print("------- Сводка -------")
    for k, v in metrics_dict.items():
        print(f"{k}: {v}")
    print(f"[info] Результаты сохранены в {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[info] Работа прервана пользователем.")