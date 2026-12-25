# Конспект: обучение spam filter, RandomizedSearchCV и утечка данных

Дата: 25 декабря 2026 года. Основано на разборе `notebooks/spam-filter_model.ipynb` в этой сессии.

## 1. Почему неправильно формировались мешки слов

Исходная конструкция создавала DataFrame с одним столбцом:

```python
X = bow_data[['lemm_text']]
```

При переборе DataFrame Python возвращает названия столбцов, а vectorizer ожидает последовательность текстов документов. Поэтому `fit_transform(X_train)` обрабатывал единственную строку `"lemm_text"`, а не сообщения.

Последствия для обоих vectorizer:

- матрица признаков имела размер `(1, 1)`;
- единственным словом в словаре становилось `lemm_text`;
- число строк признаков не совпадало с длиной `y_train`;
- ошибка обнаруживалась при обучении, хотя возникала при подготовке признаков.

Минимальное исправление — выбрать Series:

```python
X = bow_data['lemm_text']
y = bow_data['target']
```

После изменения необходимо повторно выполнить разбиение и построение признаков. Редактирование ячейки само по себе не обновляет переменные Jupyter kernel.

Для схемы без внутренней cross-validation корректно:

```python
bow_count_train = count_vectorizer.fit_transform(X_train)
bow_count_test = count_vectorizer.transform(X_test)

bow_tfidf_train = tf_idf_vectorizer.fit_transform(X_train)
bow_tfidf_test = tf_idf_vectorizer.transform(X_test)

assert bow_count_train.shape[0] == len(y_train)
assert bow_tfidf_train.shape[0] == len(y_train)
```

В test применяется только `transform`: словарь и веса не переобучаются. Для поиска параметров через CV предпочтителен вариант с Pipeline из раздела 6.

Источники: [CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html), [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).

## 2. Как организовать вложенный цикл

Словарь связывает название представления текста с данными:

```python
datasets = {
    'CountVectorizer': bow_count_train,
    'TF-IDF': bow_tfidf_train,
}

for model_name, model_config in models.items():
    for dataset_name, features in datasets.items():
        # Создать поиск, вызвать fit, сохранить результат комбинации.
        ...
```

`.items()` возвращает пару «ключ, значение». Поэтому `dataset_name` можно сразу записать рядом с метрикой, параметрами и обученной моделью.

Две модели и два представления текста дают четыре запуска поиска. Каждый запуск проверяет несколько комбинаций гиперпараметров на CV folds. Название лучшего представления нужно выбирать по общей таблице результатов, а не по последнему объекту `randCV`, оставшемуся после цикла.

`randCV.best_score_` — лучший средний validation score среди параметров текущего поиска. Он ещё не определяет победителя среди всех моделей и представлений.

Источник: [RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html).

## 3. Где объявлять scorer, cv и константы

Эти два способа эквивалентны при одинаковых настройках:

```python
scorer = make_scorer(f1_score, pos_label='spam')
# Затем передать scoring=scorer.
```

```python
# Передать прямо в конструктор:
# scoring=make_scorer(f1_score, pos_label='spam')
```

Для нескольких запусков удобно объявить общие настройки перед циклом: условия сравнения видны в одном месте. Вычислительная стоимость создания этих объектов мала по сравнению с обучением.

В проекте разумно использовать:

```python
N_SPLITS = 5
N_ITER = 10

scorer = make_scorer(f1_score, pos_label='spam')
cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)
```

`scorer` и `cv` — объекты конфигурации; записывать их имена заглавными буквами не обязательно. Числовые настройки удобно оформить константами. `RANDOM_STATE` следует брать из общего механизма воспроизводимости проекта.

Важны значения аргументов:

| Вариант | Поведение |
|---|---|
| `scoring=scorer` | Используется F1 с положительным классом `'spam'` |
| `scoring='f1'` | Используется стандартный бинарный F1 с `pos_label=1` |
| `cv=cv` | Используется явно созданный StratifiedKFold с перемешиванием |
| `cv=5` | В рассматриваемой задаче классификации используется стратификация без перемешивания |

При фиксированном целочисленном seed и одинаковых данных и порядке строк StratifiedKFold воспроизводит одинаковые разбиения. `random_state` самого RandomizedSearchCV отдельно управляет выборкой комбинаций гиперпараметров.

Источники: [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html), [RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html).

## 4. Почему best_score_ оказался nan

В разобранном коде правильный scorer был объявлен, но не использовался:

```python
scorer = make_scorer(f1_score, pos_label='spam')

# В RandomizedSearchCV оставалось:
# scoring='f1'
```

Метки `y_train` — `'ham'` и `'spam'`. Стандартный scorer искал положительный класс `1`, поэтому расчёт F1 завершался исключением:

```text
ValueError: pos_label=1 is not a valid label:
It should be one of ['ham' 'spam']
```

Модель могла успешно обучиться, но её оценка на validation fold не вычислялась. При стандартном `error_score=np.nan` поиск подставлял `nan` вместо неудачной оценки и выдавал warning. `nan` означает отсутствие корректного числового результата, а не нулевое качество модели.

Дополнительно в notebook использовалось `warnings.filterwarnings("ignore")`, скрывающее диагностические предупреждения. Внутренне обработанная ошибка scoring не обязательно попадёт во внешний `except`.

Исправление и режим диагностики:

```python
warnings.simplefilter('default')

# Аргументы RandomizedSearchCV:
# scoring=scorer,
# cv=cv,
# n_iter=N_ITER,
# random_state=RANDOM_STATE,
# error_score='raise',
```

На этапе отладки лучше убрать широкий `try/except`, чтобы видеть полный traceback. Если все оценки равны `nan`, наличие `best_params_` не доказывает успешный выбор параметров. Нельзя заменять `nan` нулём или менять метрику только ради исчезновения ошибки.

Источники: [f1_score и pos_label](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), [RandomizedSearchCV и error_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html).

## 5. Ошибки хранения и сравнения результатов

После `results = []` используется список записей. С ним нельзя работать как со словарём:

| Ошибка | Как исправить |
|---|---|
| `results[model_name] = ...` | Добавлять запись через `results.append(...)` |
| `results.items()` | Перебирать записи списка или создать DataFrame |
| `results[x]`, где `x` — название модели | Обращаться к полям отдельной записи |
| `best_score=np.inf` при неудаче | Не включать неудачный запуск в выбор лучшей модели |

F1 максимизируется. Значение `+inf` искусственно сделает ошибочный запуск победителем. Неудачные эксперименты при необходимости следует хранить с отдельным статусом и исключать из рейтинга.

Успешная запись должна содержать название модели, название представления, CV score, параметры и обученный estimator. После сортировки по убыванию score первая строка — общая лучшая комбинация. `drop_duplicates('model')` на уже отсортированной таблице позволяет выбрать лучшее представление отдельно для каждой модели.

При равенстве оценок нужен определённый порядок выбора. В примере ниже стабильная сортировка сохраняет исходный порядок перебора.

## 6. Утечка данных: почему vectorizer нужен внутри Pipeline

Утечка возникает, когда данные, предназначенные для проверки, влияют на обучение или выбор модели. Для этого необязательно использовать их правильные ответы: статистики текстов тоже могут влиять на признаки.

`fit` у vectorizer изучает корпус:

- CountVectorizer строит словарь; параметры `min_df`, `max_df`, `max_features` могут ограничивать его по статистикам корпуса.
- TfidfVectorizer дополнительно вычисляет IDF — веса, зависящие от частоты встречаемости слов среди документов.

Сначала разделить данные на train/test, обучить vectorizer на train и преобразовать test — корректно относительно test. Но если затем передать готовую train-матрицу в CV, возникает другой уровень проверки.

Пример: в `X_train` 4 000 сообщений. На одном шаге пятиfold CV классификатор получает 3 200 обучающих и 800 проверочных сообщений. Если vectorizer заранее обучен на всех 4 000, он уже использовал статистики этих 800 проверочных сообщений.

Если слово `prize` редко встречается в train fold, но часто в validation fold, обучение TF-IDF на объединённом корпусе изменит его IDF. Поэтому даже признаки обучающих сообщений зависят от проверочной части.

Для CountVectorizer с настройками по умолчанию эффект может быть слабее: слово, встречающееся только в validation, обычно не помогает классификатору, который не видел обучающих примеров с этим словом. Но отбор слов по частоте уже зависит от состава корпуса. Утечка не гарантирует сильного завышения метрики в каждом эксперименте; она нарушает независимость проверки.

Pipeline позволяет CV повторить весь процесс внутри каждого fold:

1. Обучить vectorizer только на train fold.
2. Преобразовать train fold и validation fold по полученным правилам.
3. Обучить классификатор на train fold.
4. Рассчитать метрику на validation fold.

Дело в составе данных при `fit`, а не в том, записано ли преобразование отдельной строкой. Корректную схему можно реализовать вручную; Pipeline автоматизирует её.

Фиксированные преобразования, не изучающие текущий корпус, например заранее заданная очистка текста, могут выполняться до CV. Если преобразование оценивает статистики корпуса, обучает словарь или подбирается по данным, границы train/validation необходимо учитывать.

После поиска при `refit=True` лучший pipeline переобучается на всём `X_train`. Теперь концепция «обучили мешок слов один раз и используем» применима: test и новые сообщения проходят только преобразование по сохранённым правилам.

Сам test используется для итоговой оценки после выбора модели. Если многократно выбирать модель по test score, тестовая выборка тоже становится частью процесса подбора.

Источники: [Data leakage: common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage), [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).

## 7. Итоговый пример: вложенный цикл с Pipeline

Предпосылки: уже определены `models`, `stop_words`, `RANDOM_STATE`, `N_SPLITS`, `N_ITER`; `X_train` и `X_test` — Series с текстами; положительная метка — `'spam'`. Структура `models` соответствует notebook: каждый элемент содержит `model` и `params` с параметрами классификатора.

Это рекомендуемое развитие разобранного кода: вместо готовых матриц словарь содержит объекты vectorizer. В поиск передаются тексты. Подбор происходит по F1 класса `'spam'`.

```python
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

warnings.simplefilter('default')

vectorizers = {
    'CountVectorizer': CountVectorizer(stop_words=stop_words),
    'TF-IDF': TfidfVectorizer(stop_words=stop_words),
}

scorer = make_scorer(f1_score, pos_label='spam')
cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

results = []

for model_name, model_config in models.items():
    for dataset_name, vectorizer in vectorizers.items():
        pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('model', model_config['model']),
        ])

        # Префикс указывает на шаг Pipeline, которому принадлежит параметр.
        params = {
            f'model__{name}': values
            for name, values in model_config['params'].items()
        }

        randCV = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=params,
            n_iter=N_ITER,
            scoring=scorer,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            error_score='raise',
            refit=True,
        )
        randCV.fit(X_train, y_train)

        if not np.isfinite(randCV.best_score_):
            raise ValueError(f'Некорректный score: {model_name}, {dataset_name}')

        results.append({
            'model': model_name,
            'dataset': dataset_name,
            'best_score': randCV.best_score_,
            'best_params': randCV.best_params_,
            'estimator': randCV.best_estimator_,
        })

results_df = (
    pd.DataFrame(results)
    .sort_values('best_score', ascending=False, kind='stable')
    .reset_index(drop=True)
)
display(results_df.drop(columns='estimator'))

best_per_model = results_df.drop_duplicates('model')
display(best_per_model[['model', 'dataset', 'best_score']])

best_result = results_df.iloc[0]
best_dataset_name = best_result['dataset']
best_pipeline = best_result['estimator']

# Итоговая проверка после выбора по CV; передаются исходные тексты.
y_pred = best_pipeline.predict(X_test)
test_f1 = f1_score(y_test, y_pred, pos_label='spam')

print(f"Модель: {best_result['model']}")
print(f'Представление текста: {best_dataset_name}')
print(f"CV F1: {best_result['best_score']:.4f}")
print(f'Test F1: {test_f1:.4f}')
```

Параметр `C` классификатора в Pipeline называется `model__C`, поскольку шаг назван `model`. Аналогично параметры vectorizer имели бы префикс `vectorizer__`. Переобученный vectorizer хранится внутри `best_pipeline`, поэтому вручную выбирать между `bow_count_test` и `bow_tfidf_test` больше не требуется.

Источник: [Pipeline: параметры вложенных шагов](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).

## 8. Как диагностировать подобные проблемы дальше

1. Проверить тип `X`, число сообщений и метки `y`.
2. Если используются готовые матрицы, сравнить число строк с длиной `y` и посмотреть словарь vectorizer.
3. Проверить, что созданные `scorer` и `cv` действительно передаются в поиск.
4. Включить warnings и `error_score='raise'`; при необходимости начать с `n_jobs=1` для удобного traceback.
5. Для быстрой проверки сократить число кандидатов, затем вернуть основной бюджет поиска. Seed ради улучшения метрики не менять.
6. Проверить отдельные оценки через `pd.DataFrame(randCV.cv_results_)`, особенно `split*_test_score` и `mean_test_score`.
7. После редактирования выполнить зависимые ячейки повторно. При сомнениях в состоянии kernel перезапустить notebook по порядку.
8. Выбирать комбинацию по CV, а test использовать для итоговой оценки. Сохранять весь обученный pipeline вместе с preprocessing.

## 9. Что было проверено в сессии и что осталось за её пределами

- В окружении `.venv` на небольших примерах воспроизведены ошибка передачи DataFrame в vectorizer и несовпадение числа объектов.
- Для LogisticRegression и DecisionTreeClassifier с обоими представлениями воспроизведён `nan` из-за `pos_label=1`; после передачи правильного scorer получены конечные оценки.
- На небольшом примере проверены вложенный цикл, сохранение названия представления и выбор обученной модели.
- Полный поиск на исходном датасете не выполнялся; численные результаты небольших примеров не являются оценкой качества проекта.
- При подготовке конспекта проверен синтаксис всех Python-блоков и выполнен итоговый пример с Pipeline на небольших данных: четыре комбинации, один кандидат, два folds, один worker. Оценки конечны, выбор модели и представления работает. Полный запуск примера на исходных данных проекта не выполнялся.
- Конспект не вносит изменений в notebook и не заменяет сохранённые результаты обучения.
