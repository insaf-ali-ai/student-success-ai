from student_success import i18n
from student_success.features import ADV_DERIVED, ADV_FEATURES, BASE_FEATURES, COHORT_COLUMNS, DERIVED_FEATURES


def test_every_entry_has_three_languages():
    for key, entry in i18n.all_entries().items():
        assert len(entry) == 3 and all(s.strip() for s in entry), key


def test_placeholders_match_across_languages():
    import re
    for key, (en, ur, sd) in i18n.all_entries().items():
        ph = lambda s: sorted(re.findall(r"\{(\w+)\}", s))
        assert ph(en) == ph(ur) == ph(sd), key


def test_all_features_are_translated():
    for f in BASE_FEATURES + DERIVED_FEATURES + COHORT_COLUMNS + ADV_FEATURES + ADV_DERIVED:
        assert f"feat_{f}" in i18n.keys(), f


def test_formatting_and_fallback():
    assert "Insaf" in i18n.t("credit", "sd", author="Insaf")
    assert i18n.t("does_not_exist", "ur") == "does_not_exist"
