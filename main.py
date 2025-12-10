import warnings
from methods.config.input_config import InputConfig
from methods.tdhf.td_hf import td_hf_simulation
from methods.tddft.td_dft import td_dft_simulation
from plotting.plotter import Plotter

import logging
from rich.logging import RichHandler
from rich.console import Console

# INFO is 20, DEBUG is 10. We place VERBOSE at 15.
VERBOSE = 15
DEBUG_EXTRA = 5
logging.addLevelName(VERBOSE, "VERBOSE")

# Add a method to the Logger class for easy access (e.g., logger.verbose("..."))
def verbose(self, message, *args, **kws):
    if self.isEnabledFor(VERBOSE):
        self._log(VERBOSE, message, args, **kws)
def debug_extra(self, message, *args, **kws):
    if self.isEnabledFor(DEBUG_EXTRA):
        self._log(DEBUG_EXTRA, message, args, **kws)
logging.Logger.debug_extra = debug_extra
logging.Logger.verbose = verbose



VERBOSITY_MAP = {
    0: logging.WARNING, # 30: Only show Warnings/Errors (low noise)
    1: logging.INFO,    # 20: Show Info/Warnings (standard output)
    2: VERBOSE,         # 15: Show VERBOSE/Info/Warnings (time steps)
    3: logging.DEBUG,   # 10: Show DEBUG/VERBOSE/Info... (debugging mode)
    4: DEBUG_EXTRA,     # 5: Show all debug messages (extreme debugging)
}

def setup_logging(verbosity: int):
    """Configure rich logging with custom verbosity levels."""
    # Handle verbosity levels outside 0-3 range
    log_level = VERBOSITY_MAP.get(verbosity, logging.DEBUG if verbosity > 3 else logging.WARNING)
  
    
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=Console(color_system="auto"),
                show_time=True,
                show_level=True,
                show_path=False,
                rich_tracebacks=True,
                markup=True,  # Enable markup globally
            )
        ],
        force=True,  # Override any existing config
    )
    
    # Route warnings through logging for consistent formatting
    logging.captureWarnings(True)
    warnings.simplefilter("default")

if __name__ == "__main__":
  setup_logging(verbosity=2)
  ic = InputConfig(yaml_path="input.yaml", do_input_validation=True).load()
  # Setup Logging & Warnings
  setup_logging(ic.verbosity)
  logger = logging.getLogger("MAIN")
  
  logger.info(f"Starting simulation. Method: [bold cyan]{ic.simulation_method}[/]", extra={"markup": True})
  match ic.simulation_method:
    case "hf":
      result = td_hf_simulation(ic)
    case "dft":
      result = td_dft_simulation(ic)
    case _:
      raise ValueError(f"Unknown simulation method: {ic.simulation_method}. Expected 'hf' or 'dft'.")

  # TODO: Implement general plotter
  # plotter = Plotter()
  # """
  #   The 'result' dictionary has the following structure
  #   where the 'v1', ... are the calculated values
  #   {
  #       induced_dipole: [v1, v2, v3, ...],
  #       energy: [...]
  #   }
  #   """
  # #for observable in result:
  # #  plotter.plot_observable(observable, result[observable], ic)

