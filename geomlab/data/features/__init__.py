"""Features: clean silver tables → per-cell feature families → gold model inputs.

    families.py     the six feature families per H3 cell
    dictionary.py   name, family, unit and source of every feature (config/features.yaml)
    quality.py      data-quality gate before publishing gold
    build.py        runs the families, dbt, the gate, and publishes gold
"""
