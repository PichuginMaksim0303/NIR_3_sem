"""Сравнительный анализ различных методов восстановления поверхности.

Модуль позволяет запустить несколько моделей на одном и том же
разделении данных и сравнить их между собой по стандартным метрикам
регрессии и времени обучения/предсказания. Предусмотрен запуск из
командной строки и сохранение результатов в CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Type

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.model_selection import train_test_split

from project.utils.io import load_ply_vertices
from project.evaluation.metrics import compute_metrics, timed_fit_and_predict
from project.methods.bspline import BSplineSurfaceModel
from project.methods.rbf_method import RBFSurfaceModel
from project.methods.poly_method import PolynomialSurfaceModel
from project.methods.nn_method import MLPSurfaceModel
from project.methods.kriging_method import KrigingSurfaceModel


def run_benchmarks(
    models: Iterable[Tuple[Type[Any], Dict[str, Any]]],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Запустить несколько моделей на одном и том же разбиении данных.

    Параметры
    ----------
    models:
        Итератор из пар ``(model_cls, config)``.
    XY, z:
        Координаты и целевые значения.
    test_size:
        Доля данных, выделяемая под тест.
    random_state:
        Зерно генератора для разбиения.

    Возвращает
    -----------
    DataFrame
        Строки с метриками и временами для каждой модели.
    """
    XY_train, XY_test, z_train, z_test = train_test_split(
        XY, z, test_size=test_size, random_state=random_state
    )
    rows: List[Dict[str, Any]] = []
    for model_cls, config in models:
        model = model_cls(**config)
        metrics, fit_time, pred_time = timed_fit_and_predict(
            model, XY_train, z_train, XY_test, z_test
        )
        row = {
            "method": model.get_name(),
            **{f"param_{k}": v for k, v in config.items()},
            **metrics,
            "fit_time": fit_time,
            "pred_time": pred_time,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Командная строка для сравнения методов.

    Позволяет задать список методов и их параметры, выполнить
    разбиение данных и сравнить результаты. Результаты сохраняются
    в CSV и выводятся в консоль.
    """
    parser = argparse.ArgumentParser(
        description="Сравнительный анализ нескольких методов восстановления поверхности"
    )
    parser.add_argument("--in", dest="in_path", type=str, required=True, help="Путь к .ply файлу")
    parser.add_argument("--out_dir", type=str, default="out_benchmarks", help="Каталог для результатов")
    parser.add_argument(
        "--methods",
        type=str,
        default="bspline,rbf,poly,mlp,gp",
        help="Список методов через запятую (bspline,rbf,poly,mlp,gp)",
    )
    parser.add_argument("--test_size", type=float, default=0.2, help="Доля тестовой выборки")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    # Параметры B‑сплайна
    parser.add_argument("--nx", type=int, default=30)
    parser.add_argument("--ny", type=int, default=30)
    parser.add_argument("--kx", type=int, default=3)
    parser.add_argument("--ky", type=int, default=3)
    parser.add_argument("--lam", type=float, default=1e-3)
    parser.add_argument(
        "--reg",
        type=str,
        default="identity",
        choices=["identity", "laplacian"],
    )
    parser.add_argument(
        "--knots",
        type=str,
        default="uniform",
        choices=["uniform", "quantile"],
    )
    parser.add_argument("--robust", action="store_true")
    parser.add_argument("--density", action="store_true")
    # RBF
    parser.add_argument("--rbf_smoothing", type=float, default=0.0)
    parser.add_argument(
        "--rbf_kernel",
        type=str,
        default="thin_plate_spline",
        choices=[
            "thin_plate_spline",
            "multiquadric",
            "inverse_multiquadric",
            "cubic",
            "quintic",
            "linear",
            "gaussian",
        ],
    )
    parser.add_argument("--rbf_epsilon", type=float, default=None)
    # Poly
    parser.add_argument("--poly_degree", type=int, default=3)
    # MLP
    parser.add_argument("--mlp_hidden", type=str, default="100,50")
    parser.add_argument(
        "--mlp_activation",
        type=str,
        default="relu",
        choices=["relu", "tanh", "logistic", "identity"],
    )
    parser.add_argument("--mlp_alpha", type=float, default=1e-4)
    parser.add_argument("--mlp_max_iter", type=int, default=300)
    # GP
    parser.add_argument("--gp_length_scale", type=float, default=1.0)
    parser.add_argument("--gp_noise_level", type=float, default=0.0)

    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        raise FileNotFoundError(f"Файл не найден: {in_path}")

    # Загрузка данных
    pts = load_ply_vertices(str(in_path))
    XY = pts[:, :2]
    z = pts[:, 2]

    # Разбираем скрытые слои для MLP
    try:
        mlp_hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)
        if not mlp_hidden:
            mlp_hidden = (100,)
    except Exception:
        mlp_hidden = (100,)

    # Формируем список моделей и конфигураций
    selected_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    models: List[Tuple[Type[Any], Dict[str, Any]]] = []
    for m in selected_methods:
        if m == "bspline":
            config = {
                "nx": args.nx,
                "ny": args.ny,
                "kx": args.kx,
                "ky": args.ky,
                "lam": args.lam,
                "reg": args.reg,
                "knots": args.knots,
                "robust": args.robust,
                "density": args.density,
            }
            models.append((BSplineSurfaceModel, config))
        elif m == "rbf":
            config = {
                "smoothing": args.rbf_smoothing,
                "kernel": args.rbf_kernel,
                "epsilon": args.rbf_epsilon,
            }
            models.append((RBFSurfaceModel, config))
        elif m == "poly":
            config = {"degree": args.poly_degree}
            models.append((PolynomialSurfaceModel, config))
        elif m == "mlp":
            config = {
                "hidden_layer_sizes": mlp_hidden,
                "activation": args.mlp_activation,
                "alpha": args.mlp_alpha,
                "max_iter": args.mlp_max_iter,
                "random_state": args.seed,
            }
            models.append((MLPSurfaceModel, config))
        elif m == "gp":
            config = {
                "length_scale": args.gp_length_scale,
                "noise_level": args.gp_noise_level,
            }
            models.append((KrigingSurfaceModel, config))
        else:
            raise ValueError(f"Неизвестный метод: {m}")

    # Запуск бенчмарков
    df = run_benchmarks(models, XY, z, test_size=args.test_size, random_state=args.seed)
    csv_path = out_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)

    # Печатаем сводку
    print("Результаты бенчмарка:")
    if not df.empty:
        # Сортируем по RMSE (возрастающий) и выводим
        df_sorted = df.sort_values(by=["RMSE", "fit_time"]) if "RMSE" in df.columns else df
        print(df_sorted.to_string(index=False))
    print(f"Результаты сохранены в {csv_path}")


if __name__ == "__main__":
    main()