"""pyOptSparse driver setup from a RunConfig. Defaults live in config/optimization_settings.py::OPT_DEFAULTS."""

import os

import openmdao.api as om

# Per-optimizer settings keys whose value is an output filename.
OPT_FILE_KEYS = (
    "IFILE",  # SLSQP
    "output_file",  # IPOPT
    "Print file",
    "Summary file",
)  # SNOPT


def setup_driver(prob, cfg, rundir=None):
    """Attach a pyOptSparse driver configured by ``cfg.optimizer``."""
    opt = cfg.optimizer
    settings = opt.opt_settings
    hist_file = opt.resolved_hist_file()
    if rundir is not None:
        hist_file = os.path.join(rundir.opt, os.path.basename(hist_file))
        settings = {
            k: (os.path.join(rundir.opt, os.path.basename(v)) if k in OPT_FILE_KEYS and isinstance(v, str) else v)
            for k, v in settings.items()
        }

    # A failed point raises om.AnalysisError; OpenMDAO returns fail = 1 and, for
    # optimizers outside its respects_fail_flag table (SLSQP, IPOPT), NaN values.
    # SLSQP ignores the flag; the NaN fails its line-search test and the step is
    # cut.
    prob.driver = om.pyOptSparseDriver()
    prob.driver.options["optimizer"] = opt.name
    prob.driver.options["debug_print"] = list(opt.debug_print)
    prob.driver.options["print_opt_prob"] = opt.print_opt_prob
    prob.driver.options["hist_file"] = hist_file
    if cfg.restart.hot_start:
        # Replays the recorded iterations, so finished evaluations cost no solves.
        prob.driver.options["hotstart_file"] = cfg.hot_start_path
    if rundir is not None:
        # OpenMDAO overwrites IFILE / output_file / Print file unconditionally
        # with `<output_dir>/<OPT>.out` (pyoptsparse_driver.py), discarding the
        # OPT_FILE_KEYS rewrite above. Without this the SLSQP log lands in
        # OpenMDAO's default output directory, outside the documented run layout.
        prob.driver.options["output_dir"] = rundir.opt
    # `opt_settings` resolves the per-optimizer block, so switching optimizer is
    # a one-key change rather than an if/elif chain that must be kept in sync.
    prob.driver.opt_settings = settings
    return prob.driver
