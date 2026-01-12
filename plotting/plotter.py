#import helpers.plot_functions
from typing import List, Optional, Tuple
import matplotlib.pyplot as plt
import math
import methods.shared.globals as globals
from config.input_config import InputConfig
import methods.shared.data as Data

from methods.shared.results import AnalysisResults
from methods.tdhf.td_hf import SimulationResults

# units_dict = {
#     "AU": "a.u.",
#     "TIME": "time",
# }



class PlotData:
  """"
  Holds the data for one of the graphs to be plotted.
  """
  
  axes_names: List[str]
  axes_units: List[str]
  data: Data.Data
  
  def __init__(self, axes_names: List[str], axes_units: List[str], data: Data.Data):
    self.axes_names = axes_names
    self.axes_units = axes_units
    self.data = data
    
    # validate
    
    if len(axes_names) != len(axes_units):
      raise ValueError("Length of axes_names and axes_units must be the same.")

class IndividualPulsePlotData(PlotData):
  user_name: str
  timing: float
  
  def __init__(self, pulse_user_name: int, axes_names: List[str], axes_units: List[str], data: Data.Data):
    super().__init__(axes_names, axes_units, data)
    self.pulse_user_name = pulse_user_name

def prepare_plot_data(results: AnalysisResults, ic: InputConfig) -> List[PlotData]:
  """
  Select to-be-plotted data from the simulation results based on the input configuration.
  """
  plot_data_list: List[PlotData] = []

  # Pick out to-be-plotted data based from results
  
  # absorption spectrum
  if ic.calculate_absorption_spectrum:
    absorption_spectrum = results.data_handler.get_data(name="absorption_spectrum", error_if_missing=True, type="Data")
    plot_data_list.append(PlotData(axes_names=["energy", "energy", "rel. Intensity"], axes_units=["Ha", "eV", "arb. Units"], data=absorption_spectrum))
    
  # observables
  for calculable in ic.calculables:
      match calculable.name:
        # case type starts with induced_dipole
        case "induced_dipole_x" | "induced_dipole_y" | "induced_dipole_z":
          axis = calculable.name[-1]  # get x/y/z
          dipole_data = results.data_handler.get_data(name=calculable.name, error_if_missing=True, type="Data")
          plot_data_list.append(PlotData(axes_names=["time", f"induced_dipole_{axis}"], axes_units=["a.u.", "a.u."], data=dipole_data))
  
  if ic.calculate_absorption_spectrum:
    # fill in missing induced_dipole_x/y/z plots using absorption_induced_dipole_x/y/z data if not already present
    for induced_dipole_r in ["induced_dipole_x", "induced_dipole_y", "induced_dipole_z"]:
      if induced_dipole_r in [pd.data.name for pd in plot_data_list]:
        continue
      else:
        dipole_data = results.data_handler.get_data(name=f"absorption_{induced_dipole_r}", error_if_missing=True, type="Data")
        plot_data_list.append(PlotData(axes_names=["time", f"induced_dipole_{induced_dipole_r[-1]}"], axes_units=["a.u.", "a.u."], data=dipole_data))
      
  # laser fft
  for axis in ["x", "y", "z"]:
    field_spectrum_name = f"laser_field_{axis}_spectrum"
    field_spectrum_data = results.data_handler.get_data(name=field_spectrum_name, error_if_missing=False, type="Data")
    if field_spectrum_data is not None:
      plot_data_list.append(PlotData(axes_names=["energy", "energy", "rel. Intensity"], axes_units=["Ha", "eV", "arb. Units"], data=field_spectrum_data))
  
  # laser
  # TODO for each pulse add plot data containing peak + surrounding values 
  # (walk left and right until value < threshold, e.g. 1% of peak)
  # if ic.pulses:
  #   # TODO calculate data array for each pulse individually and store them too as a PulsePlotData so they can be overlayed in the plot
  #   pulse_history: Data = results.data_handler.get_data(name="pulse_history", error_if_missing=True, type="Data") # [t, [p1(t), p2(t), ...]]
  #   for i, pulse in enumerate(ic.pulses):
  #     # extract data for this pulse
  #     pulse_data = Data.Data(name=f"pulse_{i}")
  #     for point in pulse_history.get_data():
  #       t = point[0]
  #       pulse_value = point[1][i]  # get the i-th pulse value at time t
  #       pulse_data.add_data_point([t, pulse_value], check_duplicate_points=False)
      
  #     plot_data_list.append(IndividualPulsePlotData(
  #       pulse_user_name=pulse.user_name,
  #       axes_names=["time", "a.u."],
  #       axes_units=["a.u.", "a.u."],
  #       data=pulse_data
  #     ))
  
  return plot_data_list

def plot_results(
  plot_data_list: List[PlotData],
  fig_width: float = 8.0,
  row_height: float = 2.4,
  dpi: int = 120,
  show: bool = True,
  figsize: Optional[Tuple[float, float]] = None,
):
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
    - TODO Individual laser pulses (if present) and overall laser field
  """
  print("Plotting results...")
  print(f"plot_data_list has {len(plot_data_list)} items.")
  print(f"plot_data_list: {[plot_data.data.name for plot_data in plot_data_list]}")

  if not plot_data_list:
    print("No plot data to plot.")
    return

  def _to_xy(d: Data.Data) -> Tuple[list, list]:
    pts = d.get_data()
    if not pts:
      return [], []
    x = [p[0] for p in pts]
    y = [p[1] for p in pts]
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
    Add a SECOND bottom x-axis underneath it in fs (using globals.AU_TO_FS).
    Assumes primary x is time in a.u.
    """
    au_to_fs = float(globals.AU_TO_FS)

    def forward(x_au):
      return x_au * au_to_fs

    def inverse(x_fs):
      return x_fs / au_to_fs

    secax = ax.secondary_xaxis("bottom", functions=(forward, inverse))
    secax.spines["bottom"].set_position(("outward", offset_points))
    secax.set_xlabel("time [fs]", labelpad=secondary_labelpad)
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

  field_spec_names = (
    "laser_field_x_spectrum",
    "laser_field_y_spectrum",
    "laser_field_z_spectrum",
  )
  field_spec_pds: List[PlotData] = [pd for pd in plot_data_list if pd.data.name in field_spec_names]
  field_order = {"laser_field_x_spectrum": 0, "laser_field_y_spectrum": 1, "laser_field_z_spectrum": 2}
  field_spec_pds_sorted = sorted(field_spec_pds, key=lambda pd: field_order.get(pd.data.name, 99))

  order = {"induced_dipole_x": 0, "induced_dipole_y": 1, "induced_dipole_z": 2}
  dipole_pds_sorted = sorted(dipole_pds, key=lambda pd: order.get(pd.data.name, 99))

  # IMPORTANT: absorption now takes TWO rows (eV + cm^-1)
  left_rows = (2 if absorption_pd is not None else 0) + len(dipole_pds_sorted)
  right_rows = len(field_spec_pds_sorted)

  total_rows = max(left_rows, right_rows)
  if total_rows == 0:
    print("Nothing to plot.")
    return

  ncols = 2 if right_rows > 0 else 1

  if figsize is None:
    width = fig_width * (1.75 if ncols == 2 else 1.0)
    figsize = (width, row_height * total_rows)

  fig, axes = plt.subplots(
    nrows=total_rows,
    ncols=ncols,
    figsize=figsize,
    dpi=dpi,
    constrained_layout=True,
  )

  # normalize axes to axes[r][c]
  if total_rows == 1 and ncols == 1:
    axes = [[axes]]
  elif total_rows == 1 and ncols == 2:
    axes = [list(axes)]
  elif total_rows > 1 and ncols == 1:
    axes = [[axes[r]] for r in range(total_rows)]

  # -------------------------
  # LEFT COLUMN
  # -------------------------
  r = 0

  # Absorption spectrum (top-left): eV bottom, Ha top
  if absorption_pd is not None:
    ax = axes[r][0]

    x, y = _to_xy(absorption_pd.data)
    if not x or not y:
      ax.set_title("Absorption spectrum")
      ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
      ax.axis("off")

      # also disable the wavelength axis slot
      axes[r + 1][0].axis("off")
    else:
      # x is expected: [[x_ha, x_ev], ...]
      x_ev = [xi[1] for xi in x]

      ax.plot(x_ev, y, lw=1.5)
      ax.set_title("Absorption spectrum")
      ax.set_xlabel("energy [eV]")

      if len(absorption_pd.axes_names) >= 3 and len(absorption_pd.axes_units) >= 3:
        ax.set_ylabel(f"{absorption_pd.axes_names[2]} [{absorption_pd.axes_units[2]}]")
      else:
        ax.set_ylabel("intensity [arb. units]")

      ax.grid(True, alpha=0.25)

      # Secondary top axis: Ha
      ha_to_ev = float(getattr(globals, "HA_TO_EV", 27.211386245988))
      ev_to_ha = 1.0 / ha_to_ev
      secax = ax.secondary_xaxis(
        "top",
        functions=(lambda x_ev_val: x_ev_val * ev_to_ha, lambda x_ha_val: x_ha_val * ha_to_ev),
      )
      secax.set_xlabel("energy [Ha]")

      # Absorption spectrum directly underneath in wavelength [µm]
      ax_um = axes[r + 1][0]

      # Convert E[eV] -> λ[µm] using λ(µm) = 1.239841984 / E(eV)
      ev_um = float(getattr(globals, "EV_UM", 1.239841984))  # fallback constant (eV*µm)
      xy_um = [(ev_um / xe, yi) for xe, yi in zip(x_ev, y) if xe is not None and xe != 0.0]

      if not xy_um:
        ax_um.set_xlabel("wavelength [µm]")
        ax_um.text(0.5, 0.5, "No nonzero energies to convert", ha="center", va="center", transform=ax_um.transAxes)
        ax_um.axis("off")
      else:
        # Wavelength decreases as energy increases; sort for a clean left-to-right line
        xy_um.sort(key=lambda t: t[0])
        x_um = [t[0] for t in xy_um]
        y_um = [t[1] for t in xy_um]

        ax_um.plot(x_um, y_um, lw=1.5)
        ax_um.set_xlabel("wavelength [µm]")

        # keep same y-label as above for consistency
        if len(absorption_pd.axes_names) >= 3 and len(absorption_pd.axes_units) >= 3:
          ax_um.set_ylabel(f"{absorption_pd.axes_names[2]} [{absorption_pd.axes_units[2]}]")
        else:
          ax_um.set_ylabel("intensity [arb. units]")

        ax_um.grid(True, alpha=0.25)

    r += 2

  # Dipoles below (left column)
  dipole_axes = []
  for pd in dipole_pds_sorted:
    ax = axes[r][0]
    dipole_axes.append(ax)

    x, y = _to_xy(pd.data)
    comp = pd.data.name.split("_")[-1]  # x/y/z
    ax.plot(x, y, lw=1.2, label=f"induced_dipole_{comp}")
    ax.set_ylabel(f"{pd.axes_names[1]} [{pd.axes_units[1]}]")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    r += 1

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
    fig.subplots_adjust(bottom=0.22)

  # Turn off unused left-column axes (if right column determines total_rows)
  for rr in range(r, total_rows):
    axes[rr][0].axis("off")

  # -------------------------
  # RIGHT COLUMN: field spectra
  # -------------------------
  if ncols == 2:
    rr = 0
    for pd in field_spec_pds_sorted:
      ax = axes[rr][1]

      if pd.data.name.endswith("_x_spectrum"):
        title = "Laser field spectrum (x)"
      elif pd.data.name.endswith("_y_spectrum"):
        title = "Laser field spectrum (y)"
      elif pd.data.name.endswith("_z_spectrum"):
        title = "Laser field spectrum (z)"
      else:
        title = pd.data.name

      x, y = _to_xy(pd.data)
      if not x or not y:
        ax.set_title(title)
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
      else:
        x_ev = [xi[1] for xi in x]  # [[Ha, eV], ...] -> eV for plotting

        ax.plot(x_ev, y, lw=1.5)
        ax.set_title(title)
        ax.set_xlabel("energy [eV]")

        if len(pd.axes_names) >= 3 and len(pd.axes_units) >= 3:
          ax.set_ylabel(f"{pd.axes_names[2]} [{pd.axes_units[2]}]")
        else:
          ax.set_ylabel("intensity [arb. units]")

        ax.grid(True, alpha=0.25)

        # Secondary top axis: Ha
        ha_to_ev = float(getattr(globals, "HA_TO_EV", 27.211386245988))
        ev_to_ha = 1.0 / ha_to_ev

        secax = ax.secondary_xaxis(
          "top",
          functions=(lambda x_ev_val: x_ev_val * ev_to_ha, lambda x_ha_val: x_ha_val * ha_to_ev),
        )
        secax.set_xlabel("energy [Ha]")

      rr += 1

    for rr2 in range(rr, total_rows):
      axes[rr2][1].axis("off")

  if show:
    plt.show()

def plot_simulation_results(results: AnalysisResults, ic: InputConfig):
  """
  Prepare and plot the simulation results based on the input configuration.
  """
  plot_data_list = prepare_plot_data(results, ic)
  plot_results(plot_data_list)