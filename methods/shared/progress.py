from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

# reference:
# with Progress(
#       SpinnerColumn(),
#       TextColumn("Propagating",
#                  style="green"),
#       TextColumn("{task.percentage:>6.2f}%  ",
#                   style="green"),
#       TimeElapsedColumn(),
#       TextColumn("/"),
#       TimeRemainingColumn(),
#       TextColumn(" {task.fields[t_start]:.2f} a.u.",
#                  style="dark_green"),
#       BarColumn(bar_width=15),
#       TextColumn("{task.fields[t_end]:.2f} a.u.",
#                  style="dark_green"),
#       TextColumn("time={task.fields[t_fs]:.2f}/{task.fields[t_end_fs]:.2f} fs",
#                  style="orange1"),
#       # TextColumn("  Time: t={task.fields[t]:.2f}/{task.fields[t_end]:.2f} a.u.",
#                 #  style="orange1"),
#       # current/max time in seconds/fs/... depending on scale
#       transient=False,  # keep the bar after completion
#   ) as progress:


def fmt_compact2(x: float, ljust: int | None = None, rjust: int | None = None, strip_trailing: bool = True) -> str:
  # format first, then strip trailing zeros/dot, *then* pad to requested width
  s = f"{float(x):.2f}"
  if strip_trailing:
    s = s.rstrip("0").rstrip(".")
  if s in ("-0", "-0.0", "-0.00"):
    s = "0"
  if ljust is not None:
    s = s.ljust(ljust)
  if rjust is not None:
    s = s.rjust(rjust)
  return s

def generate_progress_bar_object(time_units: str = "fs", bar_width: int = 30) -> Progress:
    """
    Generates a Rich Progress object with specific columns for tracking progress.

    Columns you need to set in the task fields:
        - t_start: Start time of the simulation (a.u.)
        - t_end: End time of the simulation (a.u.)
        - t_{time_units}: Current time in specified units (default: fs)
        - t_end_{time_units}: End time in specified units (default: fs)
    
    Returns:
        Progress: A Rich Progress object configured with specific columns.
    """
    progress = Progress(
        SpinnerColumn(),
        TextColumn("Propagating",
                   style="green"),
        TextColumn("{task.percentage:>6.2f}%  ",
                    style="green"),
        TimeElapsedColumn(),
        TextColumn("/"),
        TimeRemainingColumn(),
        TextColumn(" {task.fields[t_start]} a.u.",
                   style="dark_green"),
        BarColumn(bar_width=bar_width),
        TextColumn("{task.fields[t_end]} a.u.",
                   style="dark_green"),
        TextColumn(f"time={{task.fields[t_{time_units}]}}/{{task.fields[t_end_{time_units}]}} {time_units}",
                   style="orange1"),
        TextColumn("[dim]{task.fields[cubes]}[/]"),
        refresh_per_second=10,
        # TextColumn("  Time: t={task.fields[t]:.2f}/{task.fields[t_end]:.2f} a.u.",
                  #  style="orange1"),
        # current/max time in seconds/fs/... depending on scale
        transient=False,  # keep the bar after completion
    )
    return progress