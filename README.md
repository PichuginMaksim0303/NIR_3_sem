# Проект восстановления поверхности

Этот репозиторий содержит модульный проект на языке Python для
восстановления трёхмерной поверхности по облаку точек `.ply` в
эксплицитной модели \( z = S(x, y) \). Проект развивается в рамках
учебной практики и предусматривает экспериментальные исследования
устойчивости, подбор гиперпараметров и сравнение нескольких моделей.

## Установка

Перед запуском создайте виртуальное окружение и установите зависимости:

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# или source .venv/bin/activate для Linux/macOS
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Основные команды

- **Восстановление поверхности:**

  ```bash
  python -m project.main --in path/to/cloud.ply --method bspline \
      --nx 30 --ny 30 --kx 3 --ky 3 --lambda 1e-3 \
      --reg identity --knots uniform --grid 200 \
      --out_dir out --mesh --export_obj
  ```

  Параметр `--method` может принимать значения `bspline`, `rbf`, `poly`,
  `mlp`, `gp`. Флаг `--mesh` сохраняет треугольную сетку, а
  `--export_obj` дополнительно экспортирует её в формате OBJ.

- **Тюнинг гиперпараметров:**

  ```bash
  python -m project.tuner data/cloud.ply --out_dir out_tuning \
      --nx 24,30,36 --ny 24,30,36 --kx 2,3,4 --ky 2,3,4 \
      --lam 1e-4,1e-3,1e-2 --reg identity,laplacian \
      --knots uniform,quantile --robust True,False --density True,False \
      --cv holdout --test_size 0.2 --seed 42 --max_runtime_sec 600
  ```

- **Validation (hold‑out или k‑fold):**

  ```bash
  python -m project.evaluation.validation --in data/cloud.ply --mode holdout \
      --method bspline --nx 30 --ny 30 --kx 3 --ky 3 \
      --lam 1e-3 --reg identity --knots uniform --robust --density \
      --test_size 0.2 --seed 42 --out_dir out_validation
  ```

  Для `kfold` замените `--mode holdout` на `--mode kfold` и добавьте
  `--folds N`.

- **Noise study:**

  ```bash
  python -m project.evaluation.noise_study --in data/cloud.ply \
      --method bspline --nx 36 --ny 36 --kx 3 --ky 3 \
      --lam 1e-4 --reg identity,laplacian --knots uniform,quantile \
      --robust True,False --density True,False \
      --noise_levels 0.0,0.02,0.05 --repeats 3 --noise_mode z \
      --out_dir out_noise
  ```

- **Benchmarks:**

  ```bash
  python -m project.evaluation.benchmarks --in data/cloud.ply \
      --methods bspline,rbf,poly,mlp,gp --out_dir out_benchmarks
  ```

- **Streamlit‑приложение:**

  ```bash
  python -m streamlit run project/app/streamlit_app.py
  ```

Приложение позволяет загружать `.ply`, выбирать метод и параметры,
восстанавливать поверхность, просматривать метрики и 3D‑графики,
сохранять результаты.

## Ограничения

Модель использует эксплицитное представление \( z = S(x, y) \), поэтому
подходит только для данных, где над каждой парой координат \( x, y \)
существует единственное значение \( z \). Для поверхностей с
нависающими участками, вертикальными стенами или несколькими уровнями
поверхность будет восстанавливаться некорректно.
