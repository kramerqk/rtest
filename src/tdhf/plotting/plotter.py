#import helpers.plot_functions
from typing import List, Optional, Tuple
import matplotlib.pyplot as plt
import math
import tdhf.methods.shared.runtime_globals as runtime_globals
from tdhf.config.globals import AU_TO_FS, HA_TO_EV
from tdhf.config.input_config import InputConfig
import tdhf.methods.shared.data as Data
import logging
# 1. Get Logger
logger = logging.getLogger("tdhf.plotting")

from tdhf.methods.shared.pulse import Pulse
from tdhf.methods.shared.results import AnalysisResults
from tdhf.methods.tdhf.td_hf import SimulationResults

# units_dict = {
#     "AU": "a.u.",
#     "TIME": "time",
# }



class PlotData:
  """"
  Holds the data for one of the graphs to be plotted.
  """
  internal_plot_name: str = ""
  
  axes_names: List[str]
  axes_units: List[str]
  data: Data.Data
  
  def __init__(self, axes_names: List[str], axes_units: List[str], data: Data.Data, internal_plot_name: str = ""):
    self.axes_names = axes_names
    self.axes_units = axes_units
    self.data = data
    self.internal_plot_name = internal_plot_name
    
    # validate
    
    if len(axes_names) != len(axes_units):
      raise ValueError("Length of axes_names and axes_units must be the same.")

class IndividualPulsePlotData(PlotData):
  pulse: Pulse
  
  def __init__(self, pulse: Pulse, axes_names: List[str], axes_units: List[str], data: Data.Data):
    super().__init__(axes_names, axes_units, data)
    self.pulse = pulse


def _pad_xlim_by_fraction(
  xlim: Tuple[float, float],
  pad_fraction_of_range: float = 0.05,
  min_x: float = -math.inf,
  max_x: float = math.inf,
) -> Tuple[float, float]:
  """Pad the given xlim by a fraction of its range on both sides."""
  xmin, xmax = xlim
  x_range = xmax - xmin
  if x_range <= 0:
    return xlim
  pad_left = pad_fraction_of_range * x_range
  pad_right = pad_left
  if (xmin - pad_left) < min_x:
    pad_left = xmin - min_x
  if (xmax + pad_right) > max_x:
    pad_right = max_x - xmax
  return (xmin - pad_left, xmax + pad_right)

def _xlim_for_y_threshold(
  x_vals: List[float],
  y_vals: List[float],
  *,
  threshold_fraction_of_max: float = 0.05,
  pad_fraction_of_range: float = 0.05,
) -> Optional[Tuple[float, float]]:
  """Return a padded (xmin, xmax) where y >= threshold_fraction_of_max * max(y).

  This is meant for setting an *initial* zoom while still plotting all points.
  Returns None if no sensible range can be determined.
  """
  if not x_vals or not y_vals:
    return None
  if len(x_vals) != len(y_vals):
    raise ValueError("x_vals and y_vals must have the same length")

  y_threshold = threshold_fraction_of_max * max(abs(y) for y in y_vals)
  x_focus = [x for x, y in zip(x_vals, y_vals) if y >= y_threshold]
  if not x_focus:
    return None

  xmin = min(x_focus)
  xmax = max(x_focus)
  if xmin == xmax:
    return None

  pad_left = pad_fraction_of_range * (xmax - xmin)
  pad_right = pad_left
  if pad_left > (xmin - min(x_vals)):
    pad_left = xmin - min(x_vals)
  if pad_right > (max(x_vals) - xmax):
    pad_right = max(x_vals) - xmax
  return (xmin - pad_left, xmax + pad_right)

def prepare_plot_data(results: AnalysisResults, ic: InputConfig) -> List[PlotData]:
  """
  Select to-be-plotted data from the simulation results based on the input configuration.
  """
  num_runs = len(results.sim_data_handlers)
  
  plot_data_list: List[PlotData] = []

  # Pick out to-be-plotted data based from results
  
  # absorption spectrum
  if ic.approximate_absorption_spectrum or ic.calculate_absorption_spectrum:
    absorption_spectrum = results.data_handler.get_data(name="absorption_spectrum", error_if_missing=True, type="Data")
    plot_data_list.append(PlotData(axes_names=["energy", "energy", "Rel. Int."], axes_units=["Ha", "eV", "arb."], data=absorption_spectrum))

  # laser fft
  for axis in ["x", "y", "z"]:
    field_spectrum_name = f"laser_field_{axis}_spectrum"
    field_spectrum_data = results.data_handler.get_data(name=field_spectrum_name, error_if_missing=False, type="Data")
    if field_spectrum_data is not None:
      plot_data_list.append(PlotData(axes_names=["energy", "energy", "Rel. Int."], axes_units=["Ha", "eV", "arb."], data=field_spectrum_data))
    
  # observables
  for run in range(num_runs):
    # go through all runs and pick out induced_dipole_x/y/z
    for calculable in results.sim_input_configs[run].calculables:
        match calculable.name:
          # case type starts with induced_dipole
          case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
            axis = calculable.name[-1]  # get x/y/z
            dipole_data = results.sim_data_handlers[run].get_data(name=calculable.name, error_if_missing=True, type="Data")
            plot_data_list.append(PlotData(
              axes_names=["time", f"induced_dipole_{axis}"], 
              axes_units=["a.u.", "a.u."], 
              data=dipole_data,
              internal_plot_name=f"run_{run}_induced_dipole_{axis}"))
  
  if ic.approximate_absorption_spectrum or ic.calculate_absorption_spectrum:
    # fill in missing induced_dipole_x/y/z plots using absorption_induced_dipole_x/y/z data if not already present
    for run in range(num_runs):
      for induced_dipole_r in ["induced_dipole_x", "induced_dipole_y", "induced_dipole_z"]:
        if induced_dipole_r in [pd.data.name for pd in plot_data_list]:
          continue
        else:
          if ic.calculate_absorption_spectrum:
            # look for absorption_induced_dipole_r in the specific run it should be stored
            r_dict = {"x": 0, "y": 1, "z": 2}
            if r_dict[induced_dipole_r[-1]] != run:
              continue
          dipole_data = results.sim_data_handlers[run].get_data(name=f"absorption_{induced_dipole_r}", error_if_missing=True, type="Data")
          plot_data_list.append(PlotData(
            axes_names=["time", f"induced_dipole_{induced_dipole_r[-1]}"],
            axes_units=["a.u.", "a.u."], 
            data=dipole_data,
            internal_plot_name=f"run_{run}_absorption_{induced_dipole_r[-1]}"))
      
  
  # laser
  for run in range(num_runs):
    ic = results.sim_input_configs[run]
    if ic.pulses:
      # list of Lists of values: [[time, [pulses_r]]] where pulses_r is list of pulse-intensities at that time
      pulse_history_x = results.sim_data_handlers[run].get_data("pulse_history_x", type="List", error_if_missing=False)
      pulse_history_y = results.sim_data_handlers[run].get_data("pulse_history_y", type="List", error_if_missing=False)
      pulse_history_z = results.sim_data_handlers[run].get_data("pulse_history_z", type="List", error_if_missing=False)
      
      # for each r create PlotData for the pulse

      ic_x_pulses = [p for p in ic.pulses if p.axis == "x"]
      ic_y_pulses = [p for p in ic.pulses if p.axis == "y"]
      ic_z_pulses = [p for p in ic.pulses if p.axis == "z"]
      ic_pulses_lists = [ic_x_pulses, ic_y_pulses, ic_z_pulses]
      
      for pulse in ic.pulses:
        axis = pulse.axis
        match axis:
          case "x":
            pulse_history = pulse_history_x
            axis_idx = 0
          case "y":
            pulse_history = pulse_history_y
            axis_idx = 1
          case "z":
            pulse_history = pulse_history_z
            axis_idx = 2
          case _:
            continue  # invalid axis, skip
        
        # extract data for this pulse
        pulse_data_points = []
        for point in pulse_history:
          time = point[0]
          pulses_at_time = point[1]  # list of pulse intensities at this time
          # get index of this pulse in ic.pulses
          pulse_index_axis = ic_pulses_lists[axis_idx].index(pulse)
          if pulse_index_axis < len(pulses_at_time):
            intensity = pulses_at_time[pulse_index_axis]
            pulse_data_points.append([time, intensity])
          else:
            logger.warning(f"2 Pulse with user_name={pulse.user_name} has axis '{axis}' "
                        f"but no pulse history data seems to have been recorded for this "
                        "axis during simulation. Unclear if pulse was present. Pulse will not be plotted.")
        
        if not pulse_data_points:
          continue
        
        # create Data object
        pulse_data = Data.Data(data=pulse_data_points, name=f"pulse_{pulse.user_name}_history_{axis}", additional_info={})
        plot_data_list.append(IndividualPulsePlotData(
          pulse=pulse,
          axes_names=["time", f'Pulse "{pulse.user_name}" intensity'],
          axes_units=["a.u.", "a.u."],
          data=pulse_data,
        ))

      #check if user decided to extrapolate any data for plotting
      if ic.extrapolate_induced_dipole is not None and ic.extrapolate_induced_dipole["enabled"]:
        #extrapolate induced dipole data if present
        for calculable in ic.calculables:
          match calculable.name:
            # case type starts with induced_dipole
            case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
              induced_dipole_extrapolated = results.data_handler.get_data(f"{calculable.name}_extrapolated", type="Data", error_if_missing=True) 
              plot_data_list.append(PlotData(axes_names=["time", "induced_dipole_extrapolated"], axes_units=["a.u.", "a.u."], data=induced_dipole_extrapolated))
    
    
  return plot_data_list

def plot_results(
  plot_data_list: List[PlotData],
  fig_width: float = 8.0,
  row_height: float = 2.4,
  dpi: int = 120,
  show: bool = True,
  figsize: Optional[Tuple[float, float]] = None,
  *,
  left_hspace: float = 0.25,
  right_hspace: float = 0.20,
):
  """
  Plot the given plot data.

  Args:
    left_hspace: vertical spacing between subplots in the LEFT column (absorption + dipoles).
    right_hspace: vertical spacing between subplots in the RIGHT column (laser spectra).
  """
  """
  Plot the given plot data.
  
  This function plots *everything* in `plot_data_list`. It's job is to arrange the subplots
  in a sensible way, putting everything where it belongs. It does not decide what to plot;
  that is done in `prepare_plot_data()`.
  
  For example, `prepare_plot_data()` fills in any missing induced_dipole_x/y/z plots using 
  the absorption_induced_dipole_x/y/z data, if the user did not request
  those observables explicitly but did request the absorption spectrum. 
  `plot_results` then plots any absorption_induced_dipole_x/y/z
  or induced_dipole_x/y/z data in `plot_data_list` in the appropriate plotting space.

  Layout:
    - Absorption spectrum on top (if present)
    - Induced dipoles below, each in its own subplot (if present)
      (dipole subplots share x-axis and use the same y-limits)
    - Individual laser pulses (if present) and overall laser field
  """

  if not plot_data_list:
    logger.info("No data to plot.")
    return

  def _to_xy(d: Data.Data) -> Tuple[list, list]:
    """Extract x,y from Data. For FFT spectra, converts complex values to magnitude."""
    pts = d.get_data()
    if not pts:
      return [], []
    x = [p[0] for p in pts]
    y = [p[1] for p in pts]
    # FFT results are complex; for spectral plots we want magnitude
    if len(y) > 0 and isinstance(y[0], complex):
      y = [abs(yi) for yi in y]
    return x, y

  def _add_time_fs_secondary_xaxis_under_primary(
    ax: plt.Axes,
    *,
    offset_points: float = 40.0,
    secondary_labelpad: float = 10.0,
    secondary_tickpad: float = 6.0,
  ) -> None:
    """
    Keep the PRIMARY x-axis at the bottom in a.u.
    Add a SECOND bottom x-axis underneath it in fs (using AU_TO_FS constant).
    Assumes primary x is time in a.u.
    """
    au_to_fs = float(AU_TO_FS)

    def forward(x_au):
      return x_au * au_to_fs

    def inverse(x_fs):
      return x_fs / au_to_fs

    secax = ax.secondary_xaxis("bottom", functions=(forward, inverse))
    secax.spines["bottom"].set_position(("outward", offset_points))
    secax.set_xlabel("time [fs]", labelpad=secondary_labelpad)
    secax.tick_params(axis="x", which="both", pad=secondary_tickpad)

  def _add_energy_ha_secondary_xaxis_under_primary(
    ax: plt.Axes,
    *,
    offset_points: float = 34.0,
    secondary_labelpad: float = 10.0,
    secondary_tickpad: float = 6.0,
  ) -> None:
    """
    Keep the PRIMARY x-axis at the bottom in eV.
    Add a SECOND bottom x-axis underneath it in Ha (using HA_TO_EV constant).
    Assumes primary x is energy in eV.
    """
    ha_to_ev = float(HA_TO_EV)
    ev_to_ha = 1.0 / ha_to_ev

    def forward(x_ev):
      return x_ev * ev_to_ha

    def inverse(x_ha):
      return x_ha * ha_to_ev

    secax = ax.secondary_xaxis("bottom", functions=(forward, inverse))
    secax.spines["bottom"].set_position(("outward", offset_points))
    secax.set_xlabel("energy [Ha]", labelpad=secondary_labelpad)
    secax.tick_params(axis="x", which="both", pad=secondary_tickpad)

  absorption_pd: Optional[PlotData] = next(
    (pd for pd in plot_data_list if pd.data.name == "absorption_spectrum"),
    None,
  )

  dipole_pds: List[PlotData] = [
    pd for pd in plot_data_list
    if pd.data.name in (
      "induced_dipole_x", "induced_dipole_y", "induced_dipole_z",
      "absorption_induced_dipole_x", "absorption_induced_dipole_y", "absorption_induced_dipole_z",
    )
  ]

  # Extrapolated dipoles (for third column)
  extrapolated_dipole_pds: List[PlotData] = [
    pd for pd in plot_data_list
    if "induced_dipole_extrapolated" in pd.axes_names
  ]

  field_spec_names = (
    "laser_field_x_spectrum",
    "laser_field_y_spectrum",
    "laser_field_z_spectrum",
  )
  field_spec_pds: List[PlotData] = [pd for pd in plot_data_list if pd.data.name in field_spec_names]
  field_order = {"laser_field_x_spectrum": 0, "laser_field_y_spectrum": 1, "laser_field_z_spectrum": 2}
  field_spec_pds_sorted = sorted(field_spec_pds, key=lambda pd: field_order.get(pd.data.name, 99))

  # NEW: collect individual pulse histories (time domain), grouped by axis
  pulse_pds: List[IndividualPulsePlotData] = [
    pd for pd in plot_data_list if isinstance(pd, IndividualPulsePlotData)
  ]
  pulse_pds_by_axis = {"x": [], "y": [], "z": []}
  for pd in pulse_pds:
    ax = getattr(pd.pulse, "axis", None)
    if ax in pulse_pds_by_axis:
      pulse_pds_by_axis[ax].append(pd)

  # only add the three pulse plots if we actually have pulse data objects
  pulse_rows = 3 if pulse_pds else 0

  order = {"induced_dipole_x": 0, "induced_dipole_y": 1, "induced_dipole_z": 2}
  dipole_pds_sorted = sorted(dipole_pds, key=lambda pd: order.get(pd.data.name, 99))

  # IMPORTANT: absorption now takes TWO rows (eV + wavelength)
  left_rows = (2 if absorption_pd is not None else 0) + len(dipole_pds_sorted)
  right_rows = pulse_rows + len(field_spec_pds_sorted)
  extrapolated_rows = len(extrapolated_dipole_pds)

  if left_rows == 0 and right_rows == 0 and extrapolated_rows == 0:
    logger.info("No data to plot.")
    return

  ncols = 3 if extrapolated_rows > 0 else (2 if right_rows > 0 else 1)

  # Figure sizing: base height on the *max* stack, but keep columns independent via subgridspec.
  if figsize is None:
    width = fig_width * (2.5 if ncols == 3 else (1.75 if ncols == 2 else 1.0))
    height = row_height * max(left_rows, right_rows, extrapolated_rows, 1)
    figsize = (width, height)

  fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)

  if ncols == 3:
    outer = fig.add_gridspec(
      nrows=1,
      ncols=3,
      width_ratios=(1.0, 1.0, 1.0),
      wspace=0.25,   # space between columns
    )
  elif ncols == 2:
    outer = fig.add_gridspec(
      nrows=1,
      ncols=2,
      width_ratios=(1.0, 1.0),
      wspace=0.25,   # space between columns
    )
  else:
    outer = fig.add_gridspec(nrows=1, ncols=1)

  # Independent vertical stacks per column (this is the key change).
  left_axes: List[plt.Axes] = []
  right_axes: List[plt.Axes] = []
  extrapolated_axes: List[plt.Axes] = []

  if left_rows > 0:
    # If left is shorter than other columns, add a spacer row so left plots don't stretch.
    max_other_rows = max(right_rows, extrapolated_rows) if ncols >= 2 else 0
    left_extra = max(max_other_rows - left_rows, 0) if ncols >= 2 else 0
    if left_extra > 0:
      gs_left = outer[0, 0].subgridspec(
        nrows=left_rows + 1,
        ncols=1,
        height_ratios=[1] * left_rows + [left_extra],
        hspace=left_hspace,
      )
      left_axes = [fig.add_subplot(gs_left[i, 0]) for i in range(left_rows)]
      ax_spacer = fig.add_subplot(gs_left[left_rows, 0])
      ax_spacer.axis("off")
    else:
      gs_left = outer[0, 0].subgridspec(nrows=left_rows, ncols=1, hspace=left_hspace)
      left_axes = [fig.add_subplot(gs_left[i, 0]) for i in range(left_rows)]

  if ncols >= 2 and right_rows > 0:
    # If right is shorter than other columns, add a spacer row so right plots stack at the top.
    max_other_rows = max(left_rows, extrapolated_rows)
    right_extra = max(max_other_rows - right_rows, 0)
    if right_extra > 0:
      gs_right = outer[0, 1].subgridspec(
        nrows=right_rows + 1,
        ncols=1,
        height_ratios=[1] * right_rows + [right_extra],
        hspace=right_hspace,
      )
      right_axes = [fig.add_subplot(gs_right[i, 0]) for i in range(right_rows)]
      ax_spacer = fig.add_subplot(gs_right[right_rows, 0])
      ax_spacer.axis("off")
    else:
      gs_right = outer[0, 1].subgridspec(nrows=right_rows, ncols=1, hspace=right_hspace)
      right_axes = [fig.add_subplot(gs_right[i, 0]) for i in range(right_rows)]

  if ncols == 3 and extrapolated_rows > 0:
    # If extrapolated is shorter than other columns, add a spacer row.
    max_other_rows = max(left_rows, right_rows)
    extrap_extra = max(max_other_rows - extrapolated_rows, 0)
    if extrap_extra > 0:
      gs_extrap = outer[0, 2].subgridspec(
        nrows=extrapolated_rows + 1,
        ncols=1,
        height_ratios=[1] * extrapolated_rows + [extrap_extra],
        hspace=left_hspace,  # use same spacing as left column dipoles
      )
      extrapolated_axes = [fig.add_subplot(gs_extrap[i, 0]) for i in range(extrapolated_rows)]
      ax_spacer = fig.add_subplot(gs_extrap[extrapolated_rows, 0])
      ax_spacer.axis("off")
    else:
      gs_extrap = outer[0, 2].subgridspec(nrows=extrapolated_rows, ncols=1, hspace=left_hspace)
      extrapolated_axes = [fig.add_subplot(gs_extrap[i, 0]) for i in range(extrapolated_rows)]

  # -------------------------
  # LEFT COLUMN
  # -------------------------
  r = 0

  # Absorption spectrum (top-left): eV bottom, Ha top
  if absorption_pd is not None and left_axes:
    ax = left_axes[r]

    x, y = _to_xy(absorption_pd.data)
    if not x or not y:
      ax.set_title("Absorption spectrum")
      ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
      ax.axis("off")

      # also disable the wavelength axis slot (if present)
      if r + 1 < len(left_axes):
        left_axes[r + 1].axis("off")
    else:
      x_ev = [xi[1] for xi in x]
      ax.plot(x_ev, y, lw=1.5)

      xlim = _xlim_for_y_threshold(x_ev, y, threshold_fraction_of_max=0.05)
      if xlim is not None:
        ax.set_xlim(*xlim)
      ax.set_title("Absorption spectrum")
      ax.set_xlabel("energy [eV]")

      if len(absorption_pd.axes_names) >= 3 and len(absorption_pd.axes_units) >= 3:
        ax.set_ylabel(f"{absorption_pd.axes_names[2]} [{absorption_pd.axes_units[2]}]")
      else:
        ax.set_ylabel("intensity [arb.]")

      ax.grid(True, alpha=0.25)

      # Secondary top axis: Ha
      ha_to_ev = float(HA_TO_EV)
      ev_to_ha = 1.0 / ha_to_ev
      secax = ax.secondary_xaxis(
        "top",
        functions=(lambda x_ev_val: x_ev_val * ev_to_ha, lambda x_ha_val: x_ha_val * ha_to_ev),
      )
      secax.set_xlabel("energy [Ha]")

      # Under-plot in wavelength [µm]
      ax_um = left_axes[r + 1]
      ev_um = float(getattr(runtime_globals, "EV_UM", 1.239841984))
      xy_um = [(ev_um / xe, yi) for xe, yi in zip(x_ev, y) if xe is not None and xe != 0.0]

      if not xy_um:
        ax_um.set_xlabel("wavelength [µm]")
        ax_um.text(0.5, 0.5, "No nonzero energies to convert", ha="center", va="center", transform=ax_um.transAxes)
        ax_um.axis("off")
      else:
        xy_um.sort(key=lambda t: t[0])
        x_um = [t[0] for t in xy_um]
        y_um = [t[1] for t in xy_um]

        ax_um.plot(x_um, y_um, lw=1.5)
        ax_um.set_xlabel("wavelength [µm]")

        xlim = _xlim_for_y_threshold(x_um, y_um, threshold_fraction_of_max=0.05)
        if xlim is not None:
          ax_um.set_xlim(*xlim)

        if len(absorption_pd.axes_names) >= 3 and len(absorption_pd.axes_units) >= 3:
          ax_um.set_ylabel(f"{absorption_pd.axes_names[2]} [{absorption_pd.axes_units[2]}]")
        else:
          ax_um.set_ylabel("intensity [arb.]")

        ax_um.grid(True, alpha=0.25)

    r += 2

  # Dipoles below (left column)
  dipole_axes = []
  for pd in dipole_pds_sorted:
    if r >= len(left_axes):
      break
    ax = left_axes[r]
    dipole_axes.append(ax)

    x, y = _to_xy(pd.data)
    comp = pd.data.name.split("_")[-1]  # x/y/z

    # REMOVE per-axis title; we add one shared title for the whole dipole block below
    # ax.set_title(f"Induced dipole ({comp})")

    ax.plot(x, y, lw=1.2, label=f"induced dipole ({comp})")
    ax.set_ylabel(f"ind. dip. [{pd.axes_units[1]}]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    r += 1

  # NEW: single shared title for the dipole block (like absorption: title on the first/top axis only)
  if dipole_axes:
    dipole_axes[0].set_title("Induced dipoles")

  if dipole_axes:
    fig.align_ylabels(dipole_axes)

  if len(dipole_axes) >= 2:
    base = dipole_axes[0]
    for ax in dipole_axes[1:]:
      ax.sharex(base)
    for ax in dipole_axes[:-1]:
      ax.tick_params(labelbottom=False)

  if dipole_axes:
    ref = dipole_pds_sorted[0]
    dipole_axes[-1].set_xlabel(f"{ref.axes_names[0]} [{ref.axes_units[0]}]", labelpad=2)
    _add_time_fs_secondary_xaxis_under_primary(dipole_axes[-1], offset_points=40.0)

  # -------------------------
  # RIGHT COLUMN: pulses (time domain) + field spectra
  # -------------------------
  if right_axes:
    pulse_axes: List[plt.Axes] = right_axes[:pulse_rows] if pulse_rows > 0 else []
    spec_axes: List[plt.Axes] = right_axes[pulse_rows:] if pulse_rows > 0 else right_axes

    # ---- Pulses in time domain (top-right): one subplot per axis x/y/z
    if pulse_axes:
      # NEW: single shared title for the whole pulse-time block
      pulse_axes[0].set_title("Laser pulses (time domain)")

      ref_time = []
      for a in ("x", "y", "z"):
        if pulse_pds_by_axis[a]:
          ref_time, _ = _to_xy(pulse_pds_by_axis[a][0].data)
          break
      if not ref_time and pulse_pds:
        ref_time, _ = _to_xy(pulse_pds[0].data)
      if not ref_time:
        ref_time = [0.0, 1.0]  # fallback

      for i, axis in enumerate(("x", "y", "z")):
        if i >= len(pulse_axes):
          break
        ax = pulse_axes[i]

        # REMOVE per-axis title
        # ax.set_title(f"Laser pulses (time domain) ({axis})")

        ax.grid(True, alpha=0.25)

        axis_pulses = pulse_pds_by_axis[axis]
        if not axis_pulses:
          ax.plot(ref_time, [0.0] * len(ref_time), lw=1.2, label=f"no pulses ({axis})")
          ax.plot(ref_time, [0.0] * len(ref_time), lw=0.8, ls="--", c="k", label="total")
          if len(ref_time) >= 2:
            xmin0, xmax0 = min(ref_time), max(ref_time)
            if xmin0 != xmax0:
              ax.set_xlim(*_pad_xlim_by_fraction(
                (xmin0, xmax0),
                pad_fraction_of_range=0.05,
                min_x=min(ref_time),
                max_x=max(ref_time),
              ))
        else:
          for ppd in axis_pulses:
            t, val = _to_xy(ppd.data)
            pulse_name = getattr(ppd.pulse, "user_name", ppd.data.name)
            ax.plot(t, val, lw=1.2, label=f"{pulse_name} ({axis})")

          total_by_t: dict[float, float] = {}
          for ppd in axis_pulses:
            t, v = _to_xy(ppd.data)
            for ti, vi in zip(t, v):
              total_by_t[ti] = total_by_t.get(ti, 0.0) + vi

          t_total = sorted(total_by_t.keys())
          y_total = [total_by_t[ti] for ti in t_total]
          ax.plot(t_total, y_total, lw=0.8, ls="--", c="k", label="total")

          xlims_axis: List[Tuple[float, float]] = []
          for ppd in axis_pulses:
            t, v = _to_xy(ppd.data)
            xlim = _xlim_for_y_threshold(
              t,
              v,
              threshold_fraction_of_max=0.05,
              pad_fraction_of_range=0.00,
            )
            if xlim is not None:
              xlims_axis.append(xlim)

          if xlims_axis:
            overall_xmin = min(x0 for x0, _ in xlims_axis)
            overall_xmax = max(x1 for _, x1 in xlims_axis)
            if overall_xmin != overall_xmax:
              ax.set_xlim(*_pad_xlim_by_fraction(
                (overall_xmin, overall_xmax),
                pad_fraction_of_range=0.05,
                min_x=min(ref_time),
                max_x=max(ref_time),
              ))

        ax.set_ylabel("Rel. Int. [a.u.]")
        ax.legend(loc="best")

      pulse_axes[-1].set_xlabel("time [a.u.]", labelpad=2)

    # ---- Field spectra (right column, below pulses)
    if spec_axes:
      # NEW: single shared title for the spectra block
      spec_axes[0].set_title("Laser field spectra")

      for rr, pd in enumerate(field_spec_pds_sorted):
        if rr >= len(spec_axes):
          break
        ax = spec_axes[rr]

        # Legend label (keep per-axis legend line label)
        if pd.data.name.endswith("_x_spectrum"):
          legend_label = "Laser field spectrum (x)"
        elif pd.data.name.endswith("_y_spectrum"):
          legend_label = "Laser field spectrum (y)"
        elif pd.data.name.endswith("_z_spectrum"):
          legend_label = "Laser field spectrum (z)"
        else:
          legend_label = pd.data.name

        # REMOVE per-axis title
        # ax.set_title(legend_label)

        x, y = _to_xy(pd.data)
        if not x or not y:
          ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
          ax.axis("off")
        else:
          x_ev = [xi[1] for xi in x]
          ax.plot(x_ev, y, lw=1.5, label=legend_label)

          if len(pd.axes_names) >= 3 and len(pd.axes_units) >= 3:
            ax.set_ylabel(f"{pd.axes_names[2]} [{pd.axes_units[2]}]")
          else:
            ax.set_ylabel("intensity [arb.]")

          ax.grid(True, alpha=0.25)
          ax.legend(loc="best")

      # KEEP: xlim calculation block stays as-is (but apply to spec_axes)
      if field_spec_pds_sorted:
        xlims = []
        for pd in field_spec_pds_sorted:
          x, y = _to_xy(pd.data)
          x_ev = [xi[1] for xi in x]
          xlim = _xlim_for_y_threshold(x_ev, y, threshold_fraction_of_max=0.05)
          if xlim is not None:
            xlims.append(xlim)

        if xlims:
          overall_xmin = min(xlim[0] for xlim in xlims)
          overall_xmax = max(xlim[1] for xlim in xlims)
          # pad
          overall_xmin, overall_xmax = _pad_xlim_by_fraction((overall_xmin, overall_xmax), pad_fraction_of_range=0.05, min_x=min(x_ev), max_x=max(x_ev))
          for ax in spec_axes:
            ax.set_xlim(overall_xmin, overall_xmax)

      # Make spectra share x like dipoles + add Ha axis BELOW only on bottom spectrum subplot
      if len(spec_axes) >= 2:
        base = spec_axes[0]
        for ax in spec_axes[1:]:
          ax.sharex(base)
        for ax in spec_axes[:-1]:
          ax.tick_params(labelbottom=False)

      bottom_ax = spec_axes[-1]
      bottom_ax.set_xlabel("energy [eV]", labelpad=2)
      _add_energy_ha_secondary_xaxis_under_primary(bottom_ax, offset_points=40.0)

  # -------------------------
  # THIRD COLUMN: Extrapolated dipoles
  # -------------------------
  if extrapolated_axes and extrapolated_dipole_pds:
    extrapolated_axes[0].set_title("Extrapolated induced dipoles")

    for i, pd in enumerate(extrapolated_dipole_pds):
      if i >= len(extrapolated_axes):
        break
      ax = extrapolated_axes[i]

      x, y = _to_xy(pd.data)
      
      # Try to determine which component (x/y/z) from the original calculable name
      comp_label = f"extrapolated ({i})"
      if hasattr(pd.data, 'name') and pd.data.name:
        if '_x_' in pd.data.name:
          comp_label = "extrapolated (x)"
        elif '_y_' in pd.data.name:
          comp_label = "extrapolated (y)"
        elif '_z_' in pd.data.name:
          comp_label = "extrapolated (z)"

      ax.plot(x, y, lw=1.2, label=comp_label)
      ax.set_ylabel(f"ind. dip. [{pd.axes_units[1]}]")
      ax.grid(True, alpha=0.25)
      ax.legend(loc="best")

    # Share x-axis among extrapolated dipole plots
    if len(extrapolated_axes) >= 2:
      base = extrapolated_axes[0]
      for ax in extrapolated_axes[1:]:
        ax.sharex(base)
      for ax in extrapolated_axes[:-1]:
        ax.tick_params(labelbottom=False)

    # Add x-axis label and secondary fs axis to bottom extrapolated plot
    if extrapolated_dipole_pds:
      ref = extrapolated_dipole_pds[0]
      extrapolated_axes[-1].set_xlabel(f"{ref.axes_names[0]} [{ref.axes_units[0]}]", labelpad=2)
      _add_time_fs_secondary_xaxis_under_primary(extrapolated_axes[-1], offset_points=40.0)

    # Align y-labels
    fig.align_ylabels(extrapolated_axes)

  if show:
    plt.show()

def plot_simulation_results(results: AnalysisResults, ic: InputConfig) -> plt.Figure:
  """
  Prepare and plot the simulation results based on the input configuration.
  """
  plot_data_list = prepare_plot_data(results, ic)
  # plot_results(plot_data_list, left_hspace=0.1, right_hspace=0.1)
  plot_results(
    plot_data_list,
    fig_width=9.0,
    row_height=1.5,
    dpi=110,
    left_hspace=0.13,
    right_hspace=0.13,
    show=False,  # Don't show yet, return figure first
  )
  
  fig = plt.gcf()
  return fig