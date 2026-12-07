from src.generate_data import generate


def test_generate_one_encounter_per_patient_and_plausible_rate():
    patients, encounters = generate(n_patients=2000, seed=1)
    assert len(patients) == len(encounters) == 2000
    assert set(encounters["readmitted_30d"].unique()) <= {0, 1}
    rate = encounters["readmitted_30d"].mean()
    assert 0.05 <= rate <= 0.35


def test_generate_is_deterministic_for_a_seed():
    _, a = generate(n_patients=500, seed=7)
    _, b = generate(n_patients=500, seed=7)
    assert a.equals(b)
