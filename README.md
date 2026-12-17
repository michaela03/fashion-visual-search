# Fashion Visual Search

Курсов проект по Deep Learning на тема **„Визуално търсене на сходни дрехи (Contrastive Learning / Street-to-Shop)“**.

## Структура на проекта

```text
fashion-visual-search/
├── fashion_search/
│   ├── __init__.py
│   ├── main.py
│   ├── data/
│   │   └── __init__.py
│   ├── models/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
├── tests/
│   ├── __init__.py
│   ├── test_main.py
│   └── test_run.py
├── scripts/
├── DATA/
├── app.py
├── run.py
├── requirements.txt
├── pyproject.toml
├── .coveragerc
└── .gitignore
```

## Настройка на средата

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Стартиране

Основен entrypoint:

```bash
python run.py
```

Бъдещо Streamlit приложение:

```bash
streamlit run app.py
```

## Тестове и качество на кода

Тестовете следват BDD стандарта (`test_when_<condition>_then_<expected_behavior>`) и AAA структурата (`Arrange`, `Act`, `Assert`) с `unittest.TestCase`.

```bash
# Изпълнение на тестовете
pytest -sv

# Проверка на стил и линтинг (Ruff)
ruff check .
ruff format --check .

# Проверка на типовете (Pyrefly)
pyrefly check

# Покритие на кода
coverage run -m pytest
coverage report
```
