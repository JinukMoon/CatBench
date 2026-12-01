"""Optional D3 backend: CUDA-Dispersion (MDIL-SNU, https://github.com/MDIL-SNU/CUDA-Dispersion).

CUDA-Dispersion is GPL-3.0 and is NOT bundled with CatBench (MIT). Install it yourself
(`CUDA_ARCHS=sm_89 pip install .` from its source, nvcc and a sm_80+ GPU required) and select
it with ``DispersionCorrection(backend='cuda_dispersion')``.

Checked 2026-11-30 against simple-dftd3 1.7.0 (s9=0, same cutoffs): it agrees with the
reference at least as well as the built-in pair_d3 kernel (|dE| mostly < 1e-5 eV), and is
4-30x faster per call (pair_d3 has a ~25 ms floor per call). It is not bit-identical to
pair_d3, so the backend is recorded in result.json (dispersion.calculator) and a run is not
resumed across backends.
"""


def make_cuda_dispersion_d3(damping_type, functional_name, vdw_cutoff, cn_cutoff, **kwargs):
    if kwargs:
        # cn_func, cn_rcut, s9 (ATM three-body) ... change the energy but are not part of the
        # dispersion stamp, so a run could be resumed with different physics. Not supported.
        raise ValueError(
            f"backend='cuda_dispersion' takes only damping_type, functional_name, vdw_cutoff and "
            f"cn_cutoff (two-body D3, like pair_d3); unsupported options: {sorted(kwargs)}")
    try:
        from cuda_d3 import CudaD3Calculator
    except ImportError as e:
        raise ImportError(
            "backend='cuda_dispersion' needs the CUDA-Dispersion package (GPL-3.0, not bundled "
            "with CatBench). Install it from https://github.com/MDIL-SNU/CUDA-Dispersion, e.g.\n"
            "  CUDA_ARCHS=sm_89 pip install './CUDA-Dispersion[ase]'\n"
            f"Import error: {e}")
    if CudaD3Calculator is None:
        raise ImportError("CUDA-Dispersion is installed without ASE support (pip install ase).")

    class CudaDispersionD3Calculator(CudaD3Calculator):
        """CUDA-Dispersion D3 with the attributes CatBench stamps into result.json."""

    calc = CudaDispersionD3Calculator(functional_name, damping_type, vdw_cutoff=vdw_cutoff,
                                      cn_cutoff=cn_cutoff, s9=0.0)
    calc.damp_name = damping_type
    calc.func_name = functional_name
    calc.rthr = vdw_cutoff
    calc.cnthr = cn_cutoff
    return calc
