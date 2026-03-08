"""Исследование устойчивости моделей к шуму.

Этот модуль предоставляет функции для добавления гауссовского шума
к исходным данным и многократного обучения моделей на разных уровнях
шума. Есть возможность запускать исследование через командную
строку, сохранять подробные результаты и агрегированные метрики.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Type, Optional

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


def add_noise(
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    level: float,
    noise_mode: str = "z",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Добавить гауссовский шум в данные.

    Параметры
    ----------
    XY, z:
        Координаты и высоты исходных точек.
    level:
        Относительная величина шума (доля диапазона).
    noise_mode:
        ``"z"`` — шум добавляется только к z; ``"xyz"`` — шум
        добавляется к x, y и z по отдельности.
    rng:
        Генератор случайных чисел (для воспроизводимости).

    Возвращает
    -----------
    Tuple[np.ndarray, np.ndarray]
        Новые координаты и значения с шумом.
    """
    if rng is None:
        rng = np.random.default_rng()
    XYn = XY.copy()
    zn = z.copy()
    if noise_mode == "z":
        scale_z = level * (np.max(z) - np.min(z))
        zn = z + rng.normal(0.0, scale_z, size=z.shape)
    elif noise_mode == "xyz":
        for dim in range(2):
            col = XY[:, dim]
            scale = level * (np.max(col) - np.min(col))
            XYn[:, dim] = col + rng.normal(0.0, scale, size=col.shape)
        scale_z = level * (np.max(z) - np.min(z))
        zn = z + rng.normal(0.0, scale_z, size=z.shape)
    else:
        raise ValueError("noise_mode должен быть 'z' или 'xyz'")
    return XYn, zn


def run_noise_study(
    model_cls: Type[Any],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    config: Dict[str, Any],
    noise_levels: Iterable[float] = (0.0, 0.01, 0.02, 0.05, 0.1),
    repeats: int = 3,
    noise_mode: str = "z",
    random_state: int = 42,
) -> pd.DataFrame:
    """Выполнить исследование устойчивости модели к различным уровням шума.

    Для каждого уровня шума данные искажаются и модель обучается
    ``repeats`` раз. Результаты (метрики, времена) собираются в
    DataFrame, где присутствуют столбцы ``noise_level`` и ``repeat``.
    """
    rng_global = np.random.default_rng(random_state)
    rows: List[Dict[str, Any]] = []
    for level in noise_levels:
        for r in range(repeats):
            # Отдельный генератор для каждого повтора
            rng = np.random.default_rng(rng_global.integers(0, 2**32 - 1))
            XYn, zn = add_noise(XY, z, level, noise_mode=noise_mode, rng=rng)
            # Разделяем данные для оценки обобщающей способности
            XY_train, XY_test, z_train, z_test = train_test_split(
                XYn, zn, test_size=0.2, random_state=rng.integers(0, 2**32 - 1)
            )
            model = model_cls(**config)
            metrics, fit_time, pred_time = timed_fit_and_predict(
                model, XY_train, z_train, XY_test, z_test
            )
            row = {
                "noise_level": level,
                "repeat": r,
                "method": model.get_name(),
                **{f"param_{k}": v for k, v in config.items()},
                **metrics,
                "fit_time": fit_time,
                "pred_time": pred_time,
            }
            rows.append(row)
    return pd.DataFrame(rows)


def _parse_bool_list(text: str) -> List[bool]:
    """Преобразовать строку вида "True,False" в список булевых значений."""
    vals = [t.strip() for t in text.split(",") if t.strip()]
    result: List[bool] = []
    for v in vals:
        if v.lower() in ("true", "1", "yes", "y"):
            result.append(True)
        elif v.lower() in ("false", "0", "no", "n"):
            result.append(False)
        else:
            raise ValueError(f"Не могу интерпретировать '{v}' как булево значение")
    return result


def _parse_str_list(text: str) -> List[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def main() -> None:
    """Командная строка для исследования устойчивости к шуму.

    Позволяет указать уровни шума, количество повторов и набор
    конфигураций модели. Результаты сохраняются в CSV‑файлы с
    подробными измерениями и агрегированными метриками.
    """
    parser = argparse.ArgumentParser(
        description="Исследование устойчивости модели к шуму"
    )
    parser.add_argument("--in", dest="in_path", type=str, required=True, help="Путь к .ply файлу")
    parser.add_argument("--out_dir", type=str, default="out_noise", help="Каталог для результатов")
    parser.add_argument(
        "--method",
        type=str,
        default="bspline",
        choices=["bspline", "rbf", "poly", "mlp", "gp"],
        help="Метод восстановления поверхности",
    )
    # Параметры модели (общие)
    parser.add_argument("--nx", type=int, default=30, help="nx для B‑сплайна")
    parser.add_argument("--ny", type=int, default=30, help="ny для B‑сплайна")
    parser.add_argument("--kx", type=int, default=3, help="kx для B‑сплайна")
    parser.add_argument("--ky", type=int, default=3, help="ky для B‑сплайна")
    parser.add_argument("--lam", type=float, default=1e-3, help="lambda для B‑сплайна")
    parser.add_argument(
        "--reg",
        type=str,
        default="identity",
        help="Список регуляризаторов (через запятую): identity,laplacian",
    )
    parser.add_argument(
        "--knots",
        type=str,
        default="uniform",
        help="Список узловых стратегий (через запятую): uniform,quantile",
    )
    parser.add_argument(
        "--robust",
        type=str,
        default="False",
        help="Список флагов robust (через запятую): True,False",
    )
    parser.add_argument(
        "--density",
        type=str,
        default="False",
        help="Список флагов density (через запятую): True,False",
    )
    # Параметры RBF
    parser.add_argument("--rbf_smoothing", type=float, default=0.0, help="smoothing для RBF")
    parser.add_argument(
        "--rbf_kernel",
        type=str,
        default="thin_plate_spline",
        help="ядро для RBF (thin_plate_spline, multiquadric, ...)",
    )
    parser.add_argument("--rbf_epsilon", type=float, default=None, help="epsilon для RBF")
    # Параметр poly
    parser.add_argument("--poly_degree", type=int, default=3, help="степень полинома")
    # Параметры MLP
    parser.add_argument("--mlp_hidden", type=str, default="100,50", help="скрытые слои MLP")
    parser.add_argument("--mlp_activation", type=str, default="relu", help="функция активации MLP")
    parser.add_argument("--mlp_alpha", type=float, default=1e-4, help="L2‑регуляризация для MLP")
    parser.add_argument("--mlp_max_iter", type=int, default=300, help="максимум итераций для MLP")
    # Параметры GP
    parser.add_argument("--gp_length_scale", type=float, default=1.0, help="length_scale для GP")
    parser.add_argument("--gp_noise_level", type=float, default=0.0, help="noise_level для GP")
    # Параметры шума
    parser.add_argument(
        "--noise_levels",
        type=str,
        default="0.0,0.01,0.02,0.05,0.1",
        help="Уровни шума через запятую (например: 0.0,0.01,0.02)",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Количество повторов на каждый уровень шума")
    parser.add_argument(
        "--noise_mode",
        type=str,
        default="z",
        choices=["z", "xyz"],
        help="Режим добавления шума: только в z или во все координаты",
    )
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")

    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not in_path.exists():
        raise FileNotFoundError(f"Файл не найден: {in_path}")

    # Чтение данных
    pts = load_ply_vertices(str(in_path))
    XY = pts[:, :2]
    z = pts[:, 2]

    # Определяем классы и базовую конфигурацию по методу
    method = args.method
    if method == "bspline":
        model_cls = BSplineSurfaceModel
        # B‑сплайн поддерживает списки для ряда параметров
        regs = _parse_str_list(args.reg)
        knots_list = _parse_str_list(args.knots)
        robust_flags = _parse_bool_list(args.robust)
        density_flags = _parse_bool_list(args.density)
        configs: List[Dict[str, Any]] = []
        for reg in regs:
            for knots in knots_list:
                for robust in robust_flags:
                    for density in density_flags:
                        configs.append(
                            {
                                "nx": args.nx,
                                "ny": args.ny,
                                "kx": args.kx,
                                "ky": args.ky,
                                "lam": args.lam,
                                "reg": reg,
                                "knots": knots,
                                "robust": robust,
                                "density": density,
                            }
                        )
    elif method == "rbf":
        model_cls = RBFSurfaceModel
        configs = [
            {
                "smoothing": args.rbf_smoothing,
                "kernel": args.rbf_kernel,
                "epsilon": args.rbf_epsilon,
            }
        ]
    elif method == "poly":
        model_cls = PolynomialSurfaceModel
        configs = [
            {
                "degree": args.poly_degree,
            }
        ]
    elif method == "mlp":
        model_cls = MLPSurfaceModel
        # разбор скрытых слоев
        try:
            hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)
            if not hidden:
                hidden = (100,)
        except Exception:
            hidden = (100,)
        configs = [
            {
                "hidden_layer_sizes": hidden,
                "activation": args.mlp_activation,
                "alpha": args.mlp_alpha,
                "max_iter": args.mlp_max_iter,
                "random_state": args.seed,
            }
        ]
    elif method == "gp":
        model_cls = KrigingSurfaceModel
        configs = [
            {
                "length_scale": args.gp_length_scale,
                "noise_level": args.gp_noise_level,
            }
        ]
    else:
        raise ValueError(f"Неизвестный метод: {method}")

    # Парсим уровни шума
    noise_levels = [float(x) for x in args.noise_levels.split(",") if x]

    results: List[pd.DataFrame] = []
    errors: List[str] = []
    for cfg in configs:
        try:
            df_cfg = run_noise_study(
                model_cls,
                XY,
                z,
                cfg,
                noise_levels=noise_levels,
                repeats=args.repeats,
                noise_mode=args.noise_mode,
                random_state=args.seed,
            )
            # добавляем в результаты параметры модели (плоско)
            for k, v in cfg.items():
                df_cfg[f"param_{k}"] = v
            results.append(df_cfg)
        except Exception as e:
            msg = f"Ошибка для конфигурации {cfg}: {e}"
            print(msg)
            errors.append(msg)
    if results:
        df_all = pd.concat(results, ignore_index=True)
    else:
        df_all = pd.DataFrame()

    # Сохраняем полный CSV
    full_csv = out_dir / "noise_study_results.csv"
    df_all.to_csv(full_csv, index=False)

    # Строим агрегированную таблицу: группируем по параметрам и уровню шума
    if not df_all.empty:
        group_cols = [
            "noise_level",
            "method",
            *[c for c in df_all.columns if c.startswith("param_")],
        ]
        agg_mean = df_all.groupby(group_cols).mean(numeric_only=True)
        agg_std = df_all.groupby(group_cols).std(numeric_only=True)
        # Объединяем средние и стандартные отклонения
        # имена столбцов: <метрика>_mean, <метрика>_std
        agg = agg_mean.copy()
        agg.columns = [f"{c}_mean" for c in agg.columns]
        for col in agg_std.columns:
            agg[f"{col}_std"] = agg_std[col]
        agg = agg.reset_index()
    else:
        agg = pd.DataFrame()
    summary_csv = out_dir / "noise_study_summary.csv"
    agg.to_csv(summary_csv, index=False)

    print(f"Подробные результаты сохранены в {full_csv}")
    print(f"Сводная таблица сохранена в {summary_csv}")
    if errors:
        err_path = out_dir / "errors.log"
        with open(err_path, "w", encoding="utf-8") as f:
            for err in errors:
                f.write(err + "\n")
        print(f"Ошибки записаны в {err_path}")


if __name__ == "__main__":
    main()