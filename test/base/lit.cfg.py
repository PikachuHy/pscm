import lit.formats

config.name = 'pscm Tests'

config.test_format = lit.formats.ShTest(True)

config.test_source_root = os.path.dirname(__file__)

config.suffixes = ['.ll', '.scm']

config.environment["PATH"] = "/usr/local/opt/llvm/bin:" + config.environment["PATH"]

# The source root, so a test can put it on %load-path and (use-modules (ice-9 syncase)) the
# way an installed Guile would.
config.environment["PSCM_SOURCE_ROOT"] = config.pscm_src_dir
