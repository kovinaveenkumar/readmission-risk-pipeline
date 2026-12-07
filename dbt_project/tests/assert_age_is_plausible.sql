-- Singular test: returns rows that break the rule, so the test fails if any exist.
select encounter_id, age
from {{ ref('mart_readmission_features') }}
where age < 18 or age > 120
