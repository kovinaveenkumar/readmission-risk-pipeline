select
    encounter_id,
    patient_id,
    cast(admit_date as date) as admit_date,
    cast(length_of_stay_days as integer) as length_of_stay_days,
    lower(admission_type) as admission_type,
    coalesce(cast(n_medications as integer), 0) as n_medications,
    cast(n_comorbidities as integer) as n_comorbidities,
    cast(n_prior_admissions_12m as integer) as n_prior_admissions_12m,
    cast(readmitted_30d as integer) as readmitted_30d
from {{ source('raw', 'encounters') }}
