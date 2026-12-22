"""f4 deck step (18 Dec 2026): the November deck-joint package imports ``mppp.*``; RPP 1.1.5 holds the same modules
under other names.  This package only forwards them, so the package's scripts run unchanged on the RPP checkout in
RPP_HOME (its ``src`` must be on sys.path before this folder's use: the launcher sets PYTHONPATH).

    mppp.labels            -> rpp.labels
    mppp.calib.fiducials   -> rpp_studies.calibration.fiducials
    mppp.calib.constrain   -> rpp.calib.constrain
    mppp.sfm.deck          -> rpp_studies.calibration.deck
"""
import rpp as _rpp
__version__ = "shim-for-rpp-" + _rpp.__version__
