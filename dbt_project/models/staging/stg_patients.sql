select
    patient_id,
    cast(age as integer) as age,
    upper(sex) as sex,
    lower(insurance) as insurance
from {{ source('raw', 'patients') }}
