"""Валидация моделей восстановления поверхности.

Этот модуль предоставляет функции для выполнения hold‑out и
k‑fold кросс‑валидации для моделей, удовлетворяющих простому
интерфейсу (методы ``fit``, ``predict`` и ``get_name``). Кроме того,
реализована командная строка, позволяющая запускать валидацию из
терминала, сохранять результаты в CSV и выводить краткую
сводку.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Type

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.model_selection import train_test_split, KFold

from project.utils.io import load_ply_vertices
from project.evaluation.metrics import compute_metrics, timed_fit_and_predict
from project.methods.bspline import BSplineSurfaceModel
from project.methods.rbf_method import RBFSurfaceModel
from project.methods.poly_method import PolynomialSurfaceModel
from project.methods.nn_method import MLPSurfaceModel
from project.methods.kriging_method import KrigingSurfaceModel


def run_holdout_validation(
    model_cls: Type[Any],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    config: Dict[str, Any],
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Выполнить однократное разбиение данных на обучение и тест и
    обучить модель.

    Параметры
    ----------
    model_cls:
        Класс модели, которую нужно инстанциировать.
    XY, z:
        Матрица координат и вектор высот.
    config:
        Словарь гиперпараметров модели.
    test_size:
        Доля данных, выделяемая под тест.
    random_state:
        Зерно генератора случайных чисел для воспроизводимости.

    Возвращает
    -----------
    DataFrame
        Один ряд с метриками и временами.
    """
    XY_train, XY_test, z_train, z_test = train_test_split(
        XY, z, test_size=test_size, random_state=random_state
    )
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
    return pd.DataFrame([row])


def run_kfold_validation(
    model_cls: Type[Any],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    config: Dict[str, Any],
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Выполнить k‑fold кросс‑валидацию для заданной конфигурации модели.

    Параметры
    ----------
    model_cls:
        Класс модели, который будет инстанциирован на каждом фолде.
    XY, z:
        Матрица координат и вектор высот.
    config:
        Словарь гиперпараметров модели.
    n_splits:
        Количество фолдов.
    random_state:
        Зерно генератора случайных чисел для перемешивания данных.

    Возвращает
    -----------
    DataFrame
        Таблица с одной строкой на фолд, содержащая метрики и время.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: List[Dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(kf.split(XY), 1):
        XY_train, XY_test = XY[train_idx], XY[test_idx]
        z_train, z_test = z[train_idx], z[test_idx]
        model = model_cls(**config)
        metrics, fit_time, pred_time = timed_fit_and_predict(
            model, XY_train, z_train, XY_test, z_test
        )
        row = {
            "fold": fold,
            "method": model.get_name(),
            **{f"param_{k}": v for k, v in config.items()},
            **metrics,
            "fit_time": fit_time,
            "pred_time": pred_time,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _parse_bspline_params(args: argparse.Namespace) -> Dict[str, Any]:
    """Внутренняя функция для сбора параметров B‑сплайна из аргументов.

    При отсутствии конкретного параметра будут использованы разумные
    значения по умолчанию.
    """
    return {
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


def _parse_rbf_params(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "smoothing": args.rbf_smoothing,
        "kernel": args.rbf_kernel,
        "epsilon": args.rbf_epsilon,
    }


def _parse_poly_params(args: argparse.Namespace) -> Dict[str, Any]:
    return {"degree": args.poly_degree}


def _parse_mlp_params(args: argparse.Namespace) -> Dict[str, Any]:
    # Преобразуем строку вида "100,50" в кортеж
    try:
        hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)
        if not hidden:
            raise ValueError
    except Exception:
        hidden = (100,)
    return {
        "hidden_layer_sizes": hidden,
        "activation": args.mlp_activation,
        "alpha": args.mlp_alpha,
        "max_iter": args.mlp_max_iter,
        "random_state": args.seed,
    }


def _parse_gp_params(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "length_scale": args.gp_length_scale,
        "noise_level": args.gp_noise_level,
    }


def main() -> None:
    """Точка входа командной строки для модуля валидации.

    Позволяет запускать hold‑out или k‑fold валидацию для выбранного
    метода и сохранять результаты в CSV‑файлы. Все параметры модели
    передаются через аргументы командной строки. Документация
    выводится при запуске с флагом ``-h``.
    """
    parser = argparse.ArgumentParser(
        description="Валидация моделей восстановления поверхности (hold‑out / k‑fold)"
    )
    parser.add_argument("--in", dest="in_path", type=str, required=True, help="Путь к .ply файлу")
    parser.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Путь к файлу CSV, куда сохранить результаты (по умолчанию <out_dir>/validation_results.csv)",
    )
    parser.add_argument(
        "--agg_csv",
        type=str,
        default=None,
        help="Путь к файлу CSV, куда сохранить агрегированные результаты (по умолчанию <out_dir>/validation_summary.csv)",
    )
    parser.add_argument("--out_dir", type=str, default="out_validation", help="Каталог для результатов")
    parser.add_argument(
        "--mode", type=str, default="holdout", choices=["holdout", "kfold"], help="Тип валидации"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="bspline",
        choices=["bspline", "rbf", "poly", "mlp", "gp"],
        help="Метод восстановления поверхности",
    )
    parser.add_argument("--test_size", type=float, default=0.2, help="Доля тестовой выборки для hold‑out")
    parser.add_argument("--folds", type=int, default=5, help="Количество фолдов для k‑fold")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")

    # Параметры B‑сплайна
    parser.add_argument("--nx", type=int, default=30, help="Количество контрольных точек по x")
    parser.add_argument("--ny", type=int, default=30, help="Количество контрольных точек по y")
    parser.add_argument("--kx", type=int, default=3, help="Степень B‑сплайна по x")
    parser.add_argument("--ky", type=int, default=3, help="Степень B‑сплайна по y")
    parser.add_argument("--lam", type=float, default=1e-3, help="Параметр регуляризации")
    parser.add_argument(
        "--reg",
        type=str,
        default="identity",
        choices=["identity", "laplacian"],
        help="Тип регуляризатора",
    )
    parser.add_argument(
        "--knots",
        type=str,
        default="uniform",
        choices=["uniform", "quantile"],
        help="Тип узлового вектора",
    )
    parser.add_argument("--robust", action="store_true", help="Включить робастный режим IRLS")
    parser.add_argument("--density", action="store_true", help="Использовать плотностные веса")

    # Параметры RBF
    parser.add_argument("--rbf_smoothing", type=float, default=0.0, help="Параметр сглаживания для RBF")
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
        help="Тип ядра для RBF",
    )
    parser.add_argument(
        "--rbf_epsilon",
        type=float,
        default=None,
        help="Параметр epsilon для некоторых RBF (0 = авто)",
    )

    # Параметр полиномиальной регрессии
    parser.add_argument("--poly_degree", type=int, default=3, help="Степень полинома")

    # Параметры MLP
    parser.add_argument(
        "--mlp_hidden",
        type=str,
        default="100,50",
        help="Размеры скрытых слоёв через запятую (пример: 100,50)",
    )
    parser.add_argument(
        "--mlp_activation",
        type=str,
        default="relu",
        choices=["relu", "tanh", "logistic", "identity"],
        help="Функция активации для MLP",
    )
    parser.add_argument(
        "--mlp_alpha",
        type=float,
        default=1e-4,
        help="Параметр L2‑регуляризации для MLP",
    )
    parser.add_argument(
        "--mlp_max_iter",
        type=int,
        default=300,
        help="Максимальное число итераций для MLP",
    )

    # Параметры Gaussian Process
    parser.add_argument("--gp_length_scale", type=float, default=1.0, help="Длина корреляции для GP")
    parser.add_argument("--gp_noise_level", type=float, default=0.0, help="Уровень шума для GP")

    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        raise FileNotFoundError(f"Файл не найден: {in_path}")

    # Пути для результатов
    out_csv = Path(args.out_csv) if args.out_csv else out_dir / "validation_results.csv"
    agg_csv = Path(args.agg_csv) if args.agg_csv else out_dir / "validation_summary.csv"

    # Загрузка данных
    pts = load_ply_vertices(str(in_path))
    XY = pts[:, :2]
    z = pts[:, 2]

    # Выбор модели и сбор конфигурации
    method = args.method
    if method == "bspline":
        model_cls = BSplineSurfaceModel
        config = _parse_bspline_params(args)
    elif method == "rbf":
        model_cls = RBFSurfaceModel
        config = _parse_rbf_params(args)
    elif method == "poly":
        model_cls = PolynomialSurfaceModel
        config = _parse_poly_params(args)
    elif method == "mlp":
        model_cls = MLPSurfaceModel
        config = _parse_mlp_params(args)
    elif method == "gp":
        model_cls = KrigingSurfaceModel
        config = _parse_gp_params(args)
    else:
        raise ValueError(f"Неизвестный метод: {method}")

    # Запуск валидации
    if args.mode == "holdout":
        df = run_holdout_validation(
            model_cls,
            XY,
            z,
            config,
            test_size=args.test_size,
            random_state=args.seed,
        )
    else:
        df = run_kfold_validation(
            model_cls,
            XY,
            z,
            config,
            n_splits=args.folds,
            random_state=args.seed,
        )

    # Сохраняем полные результаты
    df.to_csv(out_csv, index=False)

    # Сохраняем агрегированные результаты
    # Среднее по всем числовым столбцам; если есть поле fold, оно не учитывается в средних
    mean_vals = df.mean(numeric_only=True)
    summary = mean_vals.to_frame().T
    summary.to_csv(agg_csv, index=False)

    # Вывод краткой сводки
    print(f"Метод: {method}")
    print(f"Параметры: {config}")
    print("Средние метрики:")
    for col, val in mean_vals.items():
        print(f"  {col}: {val:.6f}")
    print(f"Результаты сохранены в {out_csv}")
    print(f"Сводка сохранена в {agg_csv}")


if __name__ == "__main__":
    main()