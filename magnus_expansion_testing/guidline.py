#!/usr/bin/env python
import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf import ao2mo
from pyscf import dft
from pyscf.mp.mp2 import get_nocc, get_nmo

from scipy.linalg import expm, norm

einsum = lib.einsum


def get_laserpulse(rt, time):
  pulse = rt.intensity * np.exp(-0.5 * (time - rt.center) ** 2 / rt.standard_dev**2)
  return pulse


def getPertPot(rt, time):
  dipole = rt.eris.dipole.copy()
  # dipole_ao_iso =  -1.0 * np.einsum('ij->ij',dipole[2,:,:])
  dip_pert = dipole[2, :, :]
  dip_pert *= -1.0 * rt.get_laserpulse(time)
  return dip_pert


def construc_fockmatrix(rt, dm, t):
  fock = np.array(rt.eris.hcore, dtype="complex")
  fock += np.einsum("pqrs,pq->rs", rt.eris.pqrs, dm)
  fock -= 0.5 * np.einsum("prqs,pq->rs", rt.eris.pqrs, dm)
  fock += rt.getPertPot(t)
  return fock


def function(rt, t, y):
  fock = rt.construc_fockmatrix(dm=y, t=t)
  commutator = -1.0j * fock @ y
  commutator -= -1.0j * y @ fock
  return commutator


def induced_dipole_iso(rt, dm):
  dipole = rt.eris.dipole.copy()
  value = -1.0 * np.einsum("ij,ij->", dipole[2, :, :], dm)
  return value


class RT(lib.StreamObject):
  def __init__(self, mf):
    self.mol = mf.mol
    self._scf = mf
    self.verbose = self.mol.verbose
    self.stdout = self.mol.stdout
    self.max_memory = mf.max_memory

    self.intensity = 0.0
    self.standard_dev = 0.0
    self.center = 0.0

    self.eris = None
    ##################################################
    # don't modify the following attributes, they are not input options
    self._nocc = None
    self._nmo = None
    self.mo_energy = mf.mo_energy
    self.mo_coeff = mf.mo_coeff
    self.mo_occ = mf.mo_occ

  get_laserpulse = get_laserpulse
  construc_fockmatrix = construc_fockmatrix
  getPertPot = getPertPot
  function = function
  induced_dipole_iso = induced_dipole_iso

  def dump_flags(self, verbose=None):
    log = logger.new_logger(self, verbose)
    log.info("")
    log.info("******** %s ********", self.__class__)
    log.info("method = %s", self.__class__.__name__)
    nocc = self.nocc
    nvir = self.nmo - nocc
    log.info("Real-Time: nocc = %d, nvir = %d", nocc, nvir)
    return self

  @property
  def nocc(self):
    return int(np.sum(self._scf.mo_occ) // 2)

  @nocc.setter
  def nocc(self, n):
    self._nocc = n

  @property
  def nmo(self):
    return np.size(self._scf.mo_energy)

  @nmo.setter
  def nmo(self, n):
    self._nmo = n

  get_nocc = get_nocc
  get_nmo = get_nmo

  def kernel(self, mo_energy=None, mo_coeff=None, eris=None, orbs=None):
    if mo_coeff is None:
      mo_coeff = self._scf.mo_coeff
    if mo_energy is None:
      mo_energy = self._scf.mo_energy
    cput0 = (logger.process_clock(), logger.perf_counter())
    self.dump_flags()
    value = kernel(self, mo_energy, mo_coeff, eris=eris, orbs=orbs, verbose=self.verbose)

    logger.timer(self, "RT", *cput0)
    return self.mo_energy

  def ao2mo(self, mo_coeff=None):
    nmo = self.nmo
    nao = self.mo_coeff.shape[0]
    nmo_pair = nmo * (nmo + 1) // 2
    nao_pair = nao * (nao + 1) // 2
    mem_incore = (max(nao_pair**2, nmo**4) + nmo_pair**2) * 8 / 1e6
    mem_now = lib.current_memory()[0]
    if (
      self._scf._eri is not None
      and (mem_incore + mem_now < self.max_memory)
      or self.mol.incore_anyway
    ):
      return _make_eris_incore(self, mo_coeff)

    elif getattr(self._scf, "with_df", None):
      logger.warn(
        self,
        "RT Exact detected DF being used in the HF object. "
        "MO integrals are computed based on the DF 3-index tensors.",
      )
      raise NotImplementedError
      # return _make_df_eris_outcore(self, mo_coeff)

    else:
      return _make_eris_outcore(self, mo_coeff)


class _ChemistsERIs:
  """(pq|rs)

  Identical to rccsd _ChemistsERIs except no vvvv."""

  def __init__(self, mol=None):
    self.mol = mol
    self.mo_coeff = None
    self.nocc = None
    self.nmo = None

    self.dipole = None
    self.hcore = None
    self.pqrs = None

  def _common_init_(self, rt, mo_coeff=None):
    if mo_coeff is None:
      mo_coeff = rt.mo_coeff
    self.mo_coeff = mo_coeff.copy()
    self.nocc = rt.nocc
    self.nmo = np.shape(mo_coeff)[0]
    return self


def _make_eris_incore(rt, mo_coeff=None, ao2mofn=None):
  cput0 = (logger.process_clock(), logger.perf_counter())
  eris = _ChemistsERIs()
  eris._common_init_(rt, mo_coeff)
  nocc = eris.nocc
  nmo = eris.nmo

  if callable(ao2mofn):
    eri1 = ao2mofn(eris.mo_coeff).reshape([nmo] * 4)
  else:
    eri1 = ao2mo.incore.full(rt._scf._eri, eris.mo_coeff)
    eri1 = ao2mo.restore(1, eri1, nmo)

  eris.pqrs = eri1[:, :, :, :].copy()

  rt.mol.set_common_origin([0, 0, 0])
  dipole = rt.mol.intor("int1e_r")
  eris.dipole = np.einsum(
    "xab,ap,bq->xpq", dipole, eris.mo_coeff, eris.mo_coeff, optimize="optimal"
  )

  hcore = rt._scf.get_hcore()
  eris.hcore = np.einsum("ab,ap,bq->pq", hcore, eris.mo_coeff, eris.mo_coeff, optimize="optimal")

  logger.timer(rt, "RT integral transformation", *cput0)
  return eris


if __name__ == "__main__":
  from pyscf import gto, scf, tddft
  import matplotlib.pyplot as plt
  from scipy.fft import fft, fftfreq

  mol = gto.Mole()
  mol.verbose = 5
  mol.atom = "O  0.0  0.0  0.0; H 0.0 0.757 0.587; H 0.0 -0.757 0.587"
  mol.basis = "6-31g"
  mol.build()

  mf = scf.RHF(mol)
  mf.verbose = 5
  mf.kernel()

  dm0 = np.diag(mf.mo_occ)
  print("- Initial density matrix - \n", dm0)

  tdhf = RT(mf=mf)
  tdhf.intensity = 2e-5
  tdhf.standard_dev = 0.2
  tdhf.center = 0.0
  eris = tdhf.ao2mo()
  tdhf.eris = eris

  def step(func, t, y, dt):
    k1 = func(t, y)
    k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = func(t + dt, y + dt * k3)
    dm_new = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return dm_new

  dm = np.array(dm0, dtype="complex")
  dt = 0.01
  tf = 500
  time = np.arange(0.0, tf, dt)

  value = []  # induced dipole
  field = []  # laser field

  dipole = tdhf.eris.dipole.copy()
  init = -1.0 * np.einsum("ij,ij->", dipole[2, :, :], dm)

  def calculate_time_evolution_operator(dm, F=None):
    return expm(-1.0j * F * dt)

  def magnus_scf(dm,t):
    crit = 1e-16
    F_0 = tdhf.construc_fockmatrix(dm, t)
    F_mid_guess = F_0
    dm_old = dm.copy()
    while True:
      print("-> Magnus-SCF iteration")
      U = calculate_time_evolution_operator(dm,F_mid_guess)
      dm_new = U @ dm @ U.conj().T
      if norm((dm_new - dm_old))**2 < crit:
        break
      dm_old = dm_new.copy()
      fock = tdhf.construc_fockmatrix(dm_new, t+dt) # step 5 
      F_mid_guess = 0.5 * (F_0 + fock)
    """
    #extrapolation step 7
    F_extrap = 1.5 * F_mid_guess + 0.5 * F_0
    U_extrap = calculate_time_evolution_operator(dm,F_extrap)* U
    dm_final = U_extrap @ dm @ U_extrap.conj().T
    """
    return dm_new

  counter = 0
  for t in time:
    dm = magnus_scf(dm,t)
    
    # convergence test

    iso = tdhf.induced_dipole_iso(dm=np.real(dm)) # TODO why np.real?
    f = tdhf.get_laserpulse(time=t)
    ind_dip = (iso - init) * np.exp(-1.0 * 0.04 * t)
    value.append(ind_dip)
    field.append(f)
    if counter % 1 == 0:
      fock = tdhf.construc_fockmatrix(dm=dm, t=t)
      ener = 0.5 * np.trace(tdhf.eris.hcore @ dm + fock @ dm) + mf.energy_nuc()
      print("-> Time - %3f - Field - %3f - Dipole - %3f - Energy - %3f" % (t, f, ind_dip, ener))
    counter += 1

  n = len(time)
  # Fourier Transform
  value = np.array(value)
  field = np.array(field)
  ind_w = fft(value, n=n)[1 : n // 2]
  field_w = fft(field, n=n)[1 : n // 2]
  w = (fftfreq(n=n))[1 : n // 2] * ((2 * np.pi) / dt)

  mf = dft.RKS(mol)
  mf.xc = "hf"
  mf.kernel()

  # Reference LR-TDHF calculation
  mytd = tddft.TDDFT(mf)
  mytd.nstates = 2
  mytd.kernel()

  ha_to_ev = 27.2114
  speed_of_light = 137.03599908410834
  spec = ((4.0 * w * np.pi) / speed_of_light) * np.imag(ind_w / field_w)

  # Plotting data
  fig, axes = plt.subplots(1, 2, figsize=(10, 4))  # (rows, cols)

  axes[0].plot(time, value)
  axes[0].set_xlabel("time / a.u.")
  axes[0].set_ylabel("induced dipole / a.u.")

  axes[1].plot(w[:100] * ha_to_ev, spec[:100])
  axes[1].axvline(18.67125, color="black", linestyle="--", label="LR-TDHF")
  axes[1].set_xlabel("energy / eV")
  axes[1].set_ylabel("relative intensity / arb. unit")
  axes[1].legend()

  plt.tight_layout()
  plt.show()
