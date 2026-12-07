"""z105: the Navcam fiducial coverage figure counts passing detections per 128-px cell, zero at the bottom of the scale."""
from rpp_studies.calibration import plots as C


def test_coverage_counts_and_figure(tmp_path):
    f = tmp_path / "deck_detections.csv"
    f.write_text("block,image,eye,target,x_full,y_full,pass\n"
                 "b,i1,L,AFT1,100,3000,True\nb,i1,L,TDF1,200,500,True\nb,i2,R,AFT1,4000,3500,True\nb,i2,R,TDF1,10,10,False\n")
    rows = C.fiducial_coverage_rows(f)
    assert len(rows) == 3
    rec = C.plot_fiducial_coverage(rows, tmp_path / "cov.png")
    assert rec["cell_px"] == 128 and rec["eyes"]["NL"]["detections"] == 2 and rec["eyes"]["NL"]["top_half"] == 0.5
    assert rec["eyes"]["NR"]["detections"] == 1 and (tmp_path / "cov.png").is_file()
