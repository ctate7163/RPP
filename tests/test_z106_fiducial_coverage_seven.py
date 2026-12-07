"""z106: the coverage figure counts the seven rigid fiducials (TDF4 included, the bar targets not) from both passes."""
from rpp_studies.calibration import plots as C


def test_seven_targets_both_passes_min_per_image(tmp_path):
    f = tmp_path / "deck_detections.csv"
    f.write_text("block,image,eye,target,x_full,y_full,pass\n"
                 "b,i1,L,AFT1,100,3000,1\nb,i1,L,TDF4,200,500,2\nb,i1,L,LDIFF,300,600,1\nb,i1,L,TDF1,400,700,1\n"
                 "b,i1,L,TDF2,500,800,1\nb,i2,R,AFT1,4000,3500,1\nb,i2,R,TDF1,10,10,2\n")
    rows = C.fiducial_coverage_rows(f)
    assert len(rows) == 6 and {r["target"] for r in rows} == {"AFT1", "TDF4", "TDF1", "TDF2"}
    rows4 = C.fiducial_coverage_rows(f, min_per_image=4)
    assert len(rows4) == 4 and {r["image"] for r in rows4} == {"i1"}
    rec = C.plot_fiducial_coverage(rows4, tmp_path / "cov.png")
    assert rec["eyes"]["NL"]["detections"] == 4 and rec["eyes"]["NR"]["detections"] == 0
