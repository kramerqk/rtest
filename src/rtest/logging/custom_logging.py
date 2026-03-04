import logging
from rich.logging import RichHandler
from rich.console import Console
import warnings

# INFO is 20, DEBUG is 10. We place VERBOSE at 15.
VERBOSE = 15
logging.addLevelName(VERBOSE, "VERBOSE")

# Add a method to the Logger class for easy access (e.g., logger.verbose("..."))
def verbose(self, message, *args, **kws):
    if self.isEnabledFor(VERBOSE):
        self._log(VERBOSE, message, args, **kws)

logging.Logger.verbose = verbose

# Map string log levels to logging constants
LOG_LEVEL_MAP = {
    "WARNING": logging.WARNING,  # 30
    "INFO": logging.INFO,        # 20
    "VERBOSE": VERBOSE,          # 15
    "DEBUG": logging.DEBUG,      # 10
}

# Map log levels to PySCF verbosity (PySCF uses integers 0-9)
PYSCF_VERBOSITY_MAP = {
    # "WARNING": 0,  # Silent
    # "INFO": 4,     # Standard output
    # "VERBOSE": 5,  # More details
    # "DEBUG": 6,    # Full debugging
    "WARNING": 0, # dont show pysfc stuff to user
    "INFO": 0, # dont show pysfc stuff to user
    "VERBOSE": 0, # dont show pysfc stuff to user
    "DEBUG": 0, # dont show pysfc stuff to user
}

def get_pyscf_verbosity(log_level: str) -> int:
    """Convert log level string to PySCF verbosity integer."""
    return PYSCF_VERBOSITY_MAP.get(log_level, 4)

def setup_logging(log_level: str):
    """
    Configure logging for the rtest library.
    
    Args:
        log_level: One of "WARNING", "INFO", "VERBOSE", or "DEBUG"
    
    Note:
        This function configures logging for loggers starting with "rtest.".
        It uses RichHandler for pretty console output.
    """
    # Get the numeric log level
    if log_level not in LOG_LEVEL_MAP:
        raise ValueError(f"Invalid log level: {log_level}. Must be one of {list(LOG_LEVEL_MAP.keys())}")
    
    numeric_level = LOG_LEVEL_MAP[log_level]
    
    # Configure the rtest logger (not the root logger)
    rtest_logger = logging.getLogger("rtest")
    rtest_logger.setLevel(numeric_level)
    
    # Remove existing handlers to avoid duplicates
    rtest_logger.handlers.clear()
    
    # Add RichHandler
    handler = RichHandler(
        console=Console(color_system="auto"),
        show_time=True,
        show_level=True,
        show_path=False,
        rich_tracebacks=True,
        markup=True,
    )
    handler.setLevel(numeric_level)
    
    formatter = logging.Formatter("%(message)s", datefmt="[%X]")
    handler.setFormatter(formatter)
    
    rtest_logger.addHandler(handler)
    
    # Prevent propagation to root logger to avoid duplicate logs
    rtest_logger.propagate = False

    # Configure warning display based on log level
    warnings.simplefilter("default")
    
    if log_level in ["VERBOSE", "DEBUG"]:
        # At VERBOSE/DEBUG, show full warning with stack trace
        logging.captureWarnings(True)
        
        def format_warning_with_stack(message, category, filename, lineno, file=None, line=None):
            """Show warning with stack trace to see where in user code it originates."""
            import traceback
            stack = traceback.format_stack()[:-1]  # Exclude this function call
            stack_str = "".join(stack)
            logging.warning(
                f"{filename}:{lineno}: {category.__name__}: {message}\n"
                f"Stack trace (most recent call last):\n{stack_str}"
            )
        
        warnings.showwarning = format_warning_with_stack
    else:
        # At INFO/WARNING levels, use clean formatting with clickable path
        logging.captureWarnings(True)
        
        def format_warning(message, category, filename, lineno, file=None, line=None):
            """Show warning with full path for ctrl+click navigation."""
            logging.warning(f"{category.__name__}: {message} (in {filename}:{lineno})")
        
        warnings.showwarning = format_warning