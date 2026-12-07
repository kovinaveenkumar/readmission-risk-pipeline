-- One row per index encounter, with the features the model uses and the 30-day readmission label.
select
    e.encounter_id,
    e.patient_id,
    p.age,
    case when p.sex = 'F' then 1 else 0 end as is_female,
    case when p.insurance = 'commercial' then 1 else 0 end as is_commercial,
    e.length_of_stay_days,
    e.n_medications,
    e.n_comorbidities,
    e.n_prior_admissions_12m,
    case when e.admission_type = 'emergency' then 1 else 0 end as is_emergency,
    e.readmitted_30d as label
from {{ ref('stg_encounters') }} as e
inner join {{ ref('stg_patients') }} as p
    on p.patient_id = e.patient_id
