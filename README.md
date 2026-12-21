# Мониторинг модели кредитного скоринга

## Обзор проекта

ДЗ №4 курса Нетологии «Бизнес-ориентированное машинное обучение»: обучение `CatBoostClassifier` на German Credit (OpenML `credit-g`), моделирование сдвига данных, анализ data drift и признаков возможного concept drift с Evidently, аудит fairness по полу и алертинг Prometheus по правилу `ModelF1ScoreLow`. Представленные результаты получены с Evidently **0.7.23**.

**Презентация защиты (9 слайдов со скриншотами):** [PDF](presentation/HW4_Monitoring_Defense.pdf) · [PPTX](presentation/HW4_Monitoring_Defense.pptx)

Положительный класс — `good`. Модель обучена на 700 строках и проверена на 300 строках reference. Current получен повторной выборкой из reference с балансом `good`/`bad` 40/60 и добавлением 5 лет к возрасту каждого выбранного клиента. Производный признак `sex` извлекается из `personal_status` и используется для аудита, но не передаётся в модель отдельно; исходный `personal_status` входит в модель.

## Структура репозитория

```text
.
├── .gitignore
├── README.md
├── docker-compose.yml
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── drift.py
│   ├── fairness.py
│   ├── model.py
│   ├── pipeline.py
│   └── plots.py
├── monitoring/
│   ├── alerts.yml
│   ├── exporter.py
│   └── prometheus.yml
├── notebooks/
│   └── hw4_monitoring.ipynb
├── presentation/
│   ├── HW4_Monitoring_Defense.pdf
│   └── HW4_Monitoring_Defense.pptx
└── reports/
    ├── evidently_drift_report.html
    ├── metrics.json
    ├── prometheus_alert_evidence.json
    └── plots/
        ├── age_and_target_drift.png
        ├── fairness_by_sex.png
        └── prometheus_alert_firing.png
```

## Запуск проекта

Из корня проекта создайте окружение Python 3.10 или новее и установите зависимости:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Для загрузки датасета из OpenML нужен доступ к сети. Версии зависимостей, кроме нижней границы Evidently, не зафиксированы; результаты повторного запуска могут отличаться.

Запустите пайплайн (он перезаписывает отчёт, метрики и графики в `reports/`):

```bash
python -m src.pipeline
```

Повторно выполните ноутбук с сохранением результатов в исходный файл:

```bash
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/hw4_monitoring.ipynb
```

Запустите стек мониторинга из корня проекта:

```bash
docker compose up
```

Экспортер читает `reports/metrics.json` и публикует метрики на `http://localhost:8000/metrics`; интерфейс Prometheus доступен на `http://localhost:9090/alerts`. Конфигурация Compose использует имя контейнера `exporter:8000` и образы `python:3.10-slim` и `prom/prometheus:v2.53.0`.

## Результаты эксперимента

### Качество модели

F1, Precision и Recall рассчитаны для класса `good`; Macro F1 — среднее F1 двух классов. Числа округлены до четырёх знаков.

| Метрика | Baseline: reference | Drifted: current |
|---|---:|---:|
| Строк | 300 | 300 |
| `good` / `bad` | 70% / 30% | 40% / 60% |
| Средний возраст, лет | 35.88 | 40.45 |
| F1 | 0.8462 | 0.6728 |
| Macro F1 | 0.7079 | 0.6444 |
| ROC-AUC | 0.7895 | 0.7932 |
| Precision | 0.8060 | 0.5343 |
| Recall | 0.8905 | 0.9083 |
| F1 относительно порога 0.75 | выше | ниже |

Разница средних возрастов не равна ровно 5 годам: повторная выборка меняет состав клиентов до добавления возраста.

### Data и concept drift

Evidently обнаружил дрейф в **10 из 23 столбцов (43.5%)**. При этом общий флаг дрейфа датасета — `false`: доля дрейфующих столбцов не достигла порога правила. Дрейф целевой переменной и предсказаний указывает на риск concept drift, но не доказывает изменения зависимости `P(target | X)`; для этого нужен отдельный анализ размеченных данных.

| Столбец | Дрейф | p-value |
|---|---|---:|
| `age` | да | 5.44e-08 |
| `target` | да | 1.52e-13 |
| `prediction` | да | 0.0103 |

[Полный отчёт Evidently](reports/evidently_drift_report.html)

![Age and Target Drift](reports/plots/age_and_target_drift.png)

### Fairness по признаку `sex`

Selection rate — доля предсказаний `good`; TPR и FPR — доли положительных решений среди фактических `good` и `bad`. Групповые значения округлены до четырёх знаков.

| Выборка | Группа | N | Selection rate | TPR | FPR | F1 |
|---|---|---:|---:|---:|---:|---:|
| reference | male | 204 | 0.7843 | 0.8844 | 0.5263 | 0.8469 |
| reference | female | 96 | 0.7500 | 0.9048 | 0.4545 | 0.8444 |
| current | male | 198 | 0.7172 | 0.8916 | 0.5913 | 0.6578 |
| current | female | 102 | 0.6078 | 0.9459 | 0.4154 | 0.7071 |

| Агрегированная метрика | reference | current |
|---|---:|---:|
| Disparate Impact (`female / male`) | 0.956 | 0.848 |
| Demographic Parity Diff (`male − female`) | 0.034 | 0.109 |
| Equal Opportunity Diff (`male − female`) | -0.020 | -0.054 |
| FPR Diff (`male − female`) | 0.072 | 0.176 |
| Правило 4/5: меньший / больший selection rate ≥ 0.80 | выполнено | выполнено |

Правило 4/5 — диагностический ориентир. На графике слева показаны группы reference, справа — агрегированные показатели обеих выборок.

![Fairness by Sex](reports/plots/fairness_by_sex.png)

## Мониторинг и алертинг в Prometheus

Экспортер обновляет показатели из `reports/metrics.json` каждые 5 секунд. Он публикует `model_f1_score` для current; `model_f1_score_by_split`, `model_macro_f1_score` и `model_roc_auc` с меткой `split`; `model_data_drift_share`, `model_age_drift_detected` и `model_fairness_disparate_impact_ratio` для мониторинга дрейфа и fairness. Prometheus собирает метрики и проверяет правила каждые 5 секунд.

Правило `ModelF1ScoreLow` в `monitoring/alerts.yml` срабатывает, когда `model_f1_score < 0.75` непрерывно в течение `10s`; уровень — `critical`. В сохранённом [подтверждении Prometheus](reports/prometheus_alert_evidence.json) указаны `state: firing`, `model_f1_score = 0.6728` (округлено) и `activeAt: 2026-12-21T15:05:54.475946042Z`. Отрендеренное описание:

> Current binary F1 is 0.673. The score has remained below 0.75 for 10 seconds.

![Prometheus Alert FIRING](reports/plots/prometheus_alert_firing.png)

## Аналитические выводы и рекомендации

- При сдвиге возраста и баланса классов ROC-AUC остался около 0.79: ранжирование по вероятности в этом эксперименте сохранилось примерно на прежнем уровне. F1 для фиксированных решений упал с 0.8462 до 0.6728, ниже порога 0.75. На фоне снижения доли `good` Precision упал с 0.8060 до 0.5343, хотя Recall вырос. Это означает больше ошибочных положительных решений относительно числа решений `good`.
- По показателям справедливости ситуация ухудшилась: FPR Diff вырос с 0.072 до 0.176, а Disparate Impact снизился с 0.956 до 0.848 и приблизился к границе 0.80. Правило 4/5 пока выполняется, но оно не исключает различий ошибок между группами.
- В продакшене следует отслеживать входные признаки, распределение целевого класса и качество после получения меток; при устойчивом ухудшении переобучать модель на актуальных данных и проверять её на независимой выборке. Стоит перекалибровать порог классификации с учётом стоимости ошибок и контролировать fairness-метрики в CI/CD и продакшене, включая возможное влияние `personal_status` как прокси пола.
