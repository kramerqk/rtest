import logging
from rich.logging import RichHandler
from rich.console import Console
import warnings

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
    # Handle verbosity levels outside 0-4 range
    if verbosity in VERBOSITY_MAP:
        log_level = VERBOSITY_MAP[verbosity]
    elif verbosity > 4:
        log_level = DEBUG_EXTRA  # Maximum verbosity
    else:
        log_level = logging.WARNING  # Minimum verbosity
  
    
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