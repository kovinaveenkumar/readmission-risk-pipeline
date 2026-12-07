"""Single source of truth for model features, shared by training, drift checks and the API."""

FEATURES = [
    "age",
    "is_female",
    "is_commercial",
    "length_of_stay_days",
    "n_medications",
    "n_comorbidities",
    "n_prior_admissions_12m",
    "is_emergency",
]
LABEL = "label"
