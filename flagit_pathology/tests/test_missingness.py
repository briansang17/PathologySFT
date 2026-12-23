from flagit_pathology.contracts import MissingnessStatus
from flagit_pathology.pipelines.run_pipeline import run_report_pipeline


def test_explicit_negative_differs_from_not_reported():
    r_neg = "Final Diagnosis:\nInvasive carcinoma. No lymphovascular invasion identified."
    r_miss = "Final Diagnosis:\nInvasive carcinoma. Tumor measures 1.5 cm."

    _, rec_neg = run_report_pipeline("m1", r_neg)
    _, rec_miss = run_report_pipeline("m2", r_miss)

    assert rec_neg.predictions["lymphovascular_invasion"].status == MissingnessStatus.EXPLICITLY_NEGATIVE
    assert rec_neg.predictions["lymphovascular_invasion"].value == "absent"
    assert rec_miss.predictions["lymphovascular_invasion"].status == MissingnessStatus.NOT_REPORTED
    assert rec_miss.predictions["lymphovascular_invasion"].value is None


def test_tumor_size_indeterminate_vs_not_reported():
    r_ind = "Final Diagnosis:\nTumor size: cannot be assessed due to fragmentation."
    r_miss = "Final Diagnosis:\nInvasive ductal carcinoma, grade 2."

    _, rec_ind = run_report_pipeline("m3", r_ind)
    _, rec_miss = run_report_pipeline("m4", r_miss)

    assert rec_ind.predictions["tumor_size"].status == MissingnessStatus.INDETERMINATE
    assert rec_ind.predictions["tumor_size"].value is None
    assert rec_miss.predictions["tumor_size"].status == MissingnessStatus.NOT_REPORTED
    assert rec_miss.predictions["tumor_size"].value is None
