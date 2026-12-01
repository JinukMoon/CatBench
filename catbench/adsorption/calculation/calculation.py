"""
Adsorption energy calculation module for CatBench.

This module provides the AdsorptionCalculation class for performing
adsorption energy benchmarking calculations with MLIPs.
"""

import json
import os
import shutil
import traceback
import warnings

import numpy as np
from ase.geometry import find_mic
from ase.io import write

from catbench.config import CALCULATION_DEFAULTS, get_default
from catbench.utils.calculation_utils import (
    energy_cal_gas, energy_cal_single, energy_cal,
    calc_displacement, find_median_index, get_fixed_indices, NumpyEncoder
)
from catbench.utils.io_utils import (
    create_calculation_directories, get_result_directory, get_raw_data_path,
    load_existing_results, save_calculation_results, get_calculation_settings
)
from catbench.utils.structure_dedup import reuse_key


class AdsorptionCalculation:
    """
    Adsorption energy calculation class for MLIP benchmarking.
    
    This class provides a comprehensive interface for running adsorption energy
    benchmarks with Machine Learning Interatomic Potentials (MLIPs) across 
    different calculation modes and datasets.
    
    Calculation Modes:
        basic: Standard benchmarking with multiple calculator seeds
               - Runs full relaxation calculations for both slab and adsorbate
               - Includes single-point calculations for comparison
               - Collects data for later anomaly detection during analysis
               - Equivalent to core.execute_benchmark function
               
        oc20: Open Catalyst 2020 dataset specific calculations
              - For OC20 data structure and workflow
              - Focuses on adsorbate calculations only
              - Includes single-point calculations for comparison
              - Equivalent to core.execute_benchmark_OC20 function
    
    Input File Requirements:
        - JSON files: {benchmark}_adsorption.json containing reference structures and energies
        - Calculator objects: ASE-compatible MLIP calculators (list)
        
    Output Files:
        - JSON result files: {MLIP_name}_result.json with detailed calculation data
        - JSON gas files: {MLIP_name}_gases.json with gas molecule energies
        - Trajectory files: ASE trajectory files in extxyz format
        - Log files: Detailed calculation logs for each structure
        
    Args:
        calculators (list): List of ASE-compatible MLIP calculators for benchmarking.
        mode (str): Calculation mode - "basic" or "oc20". Default: "basic"
        mlip_name (str): Name identifier for the MLIP being benchmarked.
        benchmark (str): Name of the benchmark dataset (JSON file basename).
        f_crit_relax (float, optional): Force convergence criterion in eV/Å. Default: 0.05
        n_crit_relax (int, optional): Maximum optimization steps. Default: 999
        rate (float, optional): If set, fixes the bottom `rate` fraction of atoms by z-coordinate (legacy override). Default None = use the structure's stored FixAtoms constraints.
        damping (float, optional): Damping factor for optimization. Default: 1.0
        optimizer (str, optional): ASE optimizer name. Default: "LBFGS"
        save_step (int, optional): Save results every N calculations. Default: 50
        
    Raises:
        ValueError: If mode is not valid or required parameters are missing.
        FileNotFoundError: If benchmark data file is not found.
    """
    
    def __init__(self, calculators, mode="basic", **kwargs):
        """
        Initialize adsorption energy calculation.
        
        Args:
            calculators: List of ASE calculators for MLIP evaluation
            mode (str): Calculation mode ("basic" or "oc20"). Default: "basic"
            **kwargs: Additional configuration parameters including:
                - benchmark: Name of the benchmark dataset  
                - save_step: Save results every N calculations
                - restart: Continue from previous calculation
                - f_crit_relax: Force convergence criterion for relaxation
                - n_crit_relax: Maximum number of relaxation steps
                - rate: If set (float), fix bottom `rate` fraction of atoms by z-coordinate (legacy override); None = use the structure's stored FixAtoms constraints
                - damping: Damping factor for optimization
                
        Raises:
            ValueError: If mode is invalid or calculators list is empty
        """
        # Validate mode
        valid_modes = ["basic", "oc20"]
        if mode not in valid_modes:
            raise ValueError(f"Mode must be one of {valid_modes}, got: {mode}")
        
        self.mode = mode
        
        # Handle calculator input - both modes require list of calculators
        if not isinstance(calculators, list) or len(calculators) == 0:
            raise ValueError("Both basic and OC20 modes require a non-empty list of calculators")
        self.calculators = calculators
        
        # Validate required parameters
        required_keys = ["mlip_name", "benchmark"]
        for key in required_keys:
            if key not in kwargs:
                raise ValueError(f"Missing required parameter: {key}")
        
        # Store configuration
        self.config = kwargs
        self.mlip_name = kwargs["mlip_name"]
        self.benchmark = kwargs["benchmark"]
        
        # Set configuration parameters
        self._set_default_params()
        
    def _set_default_params(self):
        """Set configuration parameters with appropriate defaults."""
        # Warn (don't silently ignore) on knobs removed in 1.1.1: fixing is now
        # purely the structure's stored FixAtoms, so an explicit rate/z_target/
        # fix_z would change a user's intended behavior without notice.
        for legacy in ("rate", "z_target", "fix_z"):
            if legacy in self.config:
                warnings.warn(
                    f"'{legacy}' was removed in CatBench 1.1.1 and is ignored; "
                    "atom fixing now uses the structure's stored FixAtoms only.",
                    stacklevel=2,
                )
        # Apply configuration defaults
        for key, default_value in CALCULATION_DEFAULTS.items():
            if key not in self.config:
                self.config[key] = get_default(key, CALCULATION_DEFAULTS)

    def _relax_sig(self):
        """Signature of the settings that determine a relaxation result. The slab
        cache is only valid while these are unchanged; a change invalidates it."""
        return [
            str(self.config.get("optimizer")),
            self.config.get("f_crit_relax"),
            self.config.get("n_crit_relax"),
            self.config.get("damping"),
            # 1.1.5: D3 on/off (and its parameters) changes every relaxed energy, so a
            # cache written with a different dispersion setup must not be reused.
            json.dumps(self._dispersion_info(), sort_keys=True),
            # 1.1.6: so does the model head/task of a multi-head model.
            json.dumps(self._calculator_info(), sort_keys=True),
            # 1.1.8: and the in-memory input repairs (they change cells / reference surface)
            json.dumps(self._input_fixes_sig(), sort_keys=True),
        ]

    def _input_fixes_sig(self):
        """Repairs applied to the loaded input (None when nothing was changed)."""
        return getattr(self, "_input_meta", {}).get("input_fixes")

    # Attributes through which multi-head/multi-task MLIP calculators expose the
    # head they actually use: MACE (head, available_heads), fairchem UMA (task_name),
    # SevenNet (modal).
    _CALC_ID_ATTRS = ("head", "task_name", "modal")

    def _calculator_info(self):
        """Model calculator(s) and the head/task they actually use (1.1.6), read from the
        calculator objects, not from mlip_name. Multi-head models can silently fall back
        to a default head when given an unknown name (mace-torch 0.3.15: head='oc20' ->
        'omat_pbe' with only a logging warning), so the resolved value is what is stamped."""
        if getattr(self, "_calc_cache", None) is not None:
            return self._calc_cache
        per_calc = []
        for calc in self.calculators:
            parts = []
            stack = [calc]
            while stack:
                c = stack.pop()
                subs = getattr(c, "calcs", None) or getattr(getattr(c, "mixer", None), "calcs", None)
                if subs:
                    stack.extend(subs)
                    continue
                name = type(c).__name__
                if "D3" in name.upper() or "DFTD" in name.upper():
                    continue          # dispersion layer: stamped by _dispersion_info
                part = {"class": name}
                for attr in self._CALC_ID_ATTRS:
                    try:
                        v = getattr(c, attr, None)
                    except Exception:
                        v = None
                    if isinstance(v, str) and v:
                        part[attr] = v
                try:
                    heads = getattr(c, "available_heads", None)
                except Exception:
                    heads = None
                if isinstance(heads, (list, tuple)) and len(heads) > 1 and all(isinstance(h, str) for h in heads):
                    part["available_heads"] = list(heads)
                parts.append(part)
            parts.sort(key=lambda p: json.dumps(p, sort_keys=True))
            per_calc.append(parts[0] if len(parts) == 1 else {"components": parts})
        info = dict(per_calc[0]) if per_calc else {"class": "unknown"}
        if any(p != per_calc[0] for p in per_calc):
            # keep every identity, in calculator order: [a, b] and [a, c] must not collide
            info = {"per_calculator": per_calc, "warning": "calculators differ in model/head/task"}
        self._calc_cache = info
        return info

    def _selects_head(self):
        """True if a model calculator exposes a real head/task/modal choice (1.1.7):
        a task_name or modal, or several available heads. A single-head MACE model
        (head='Default', one head) does not count."""
        def walk(x):
            if isinstance(x, dict):
                if "task_name" in x or "modal" in x or "available_heads" in x:
                    return True
                return any(walk(v) for v in x.values())
            if isinstance(x, list):
                return any(walk(v) for v in x)
            return False
        return walk(self._calculator_info())

    def _dispersion_info(self):
        """Dispersion correction actually attached to the calculators (introspected,
        not inferred from mlip_name). {"method": "none"} when no D3 layer is found."""
        if getattr(self, "_disp_cache", None) is not None:
            return self._disp_cache
        found = []
        classes = set()
        for calc in self.calculators:
            stack = [calc]
            while stack:
                c = stack.pop()
                classes.add(type(c).__name__)
                subs = getattr(c, "calcs", None) or getattr(getattr(c, "mixer", None), "calcs", None)
                if subs:
                    stack.extend(subs)
                    continue
                name = type(c).__name__
                if "D3" in name.upper() or "DFTD" in name.upper():
                    found.append({
                        "method": "D3",
                        "calculator": name,
                        "damping": getattr(c, "damp_name", getattr(c, "damping", "unknown")),
                        "functional": getattr(c, "func_name", getattr(c, "xc", "unknown")),
                        "vdw_cutoff": getattr(c, "rthr", None),
                        "cn_cutoff": getattr(c, "cnthr", None),
                    })
        if found:
            info = dict(found[0])
            if any(f != found[0] for f in found):
                info["warning"] = "calculators differ in dispersion setup"
        else:
            info = {"method": "none"}
        info["calculator_classes"] = sorted(classes)
        self._disp_cache = info
        return info

    def _device_info(self):
        """GPU actually used by this process (CUDA context initialised), else cpu/unknown."""
        import socket
        info = {"hostname": socket.gethostname(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        import sys as _sys
        # Ask each framework that is actually loaded. Only a framework that holds a
        # GPU context confirms the device; nvidia-smi can only say which GPU the job
        # was *given* (confirmed=False).
        torch = _sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
                idx = torch.cuda.current_device()
                info.update(name=torch.cuda.get_device_name(idx), type="cuda", source="torch",
                            confirmed=True)
                return info
        except Exception:
            pass
        try:
            tf = _sys.modules.get("tensorflow")
            if tf is not None:
                gpus = tf.config.list_physical_devices("GPU")
                if gpus:
                    det = tf.config.experimental.get_device_details(gpus[0])
                    info.update(name=det.get("device_name", "GPU (tensorflow)"), type="cuda",
                                source="tensorflow", confirmed=True)
                    return info
        except Exception:
            pass
        try:
            jax = _sys.modules.get("jax")
            if jax is not None:
                devs = [d for d in jax.devices() if d.platform == "gpu"]
                if devs:
                    info.update(name=getattr(devs[0], "device_kind", "GPU (jax)"), type="cuda",
                                source="jax", confirmed=True)
                    return info
        except Exception:
            pass
        if torch is not None and not any(m in _sys.modules for m in ("tensorflow", "jax")):
            # torch model that never opened a CUDA context -> it ran on the CPU
            info.update(name="cpu (no CUDA context)", type="cpu", source="torch", confirmed=True)
            return info
        try:
            import subprocess
            rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            gpus = [[c.strip() for c in r.split(",", 2)] for r in rows if r.count(",") >= 2]
            vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            if gpus and vis not in (None, "", "-1", "NoDevFiles"):
                first = vis.split(",")[0].strip()
                # nvidia-smi ignores CUDA_VISIBLE_DEVICES: map index or UUID ourselves
                match = [g for g in gpus if first in (g[0], g[1]) or g[1].startswith(first)]
                if not match and len(gpus) == 1:
                    match = gpus      # cgroup-restricted job: only its own GPU is listed
                if match:
                    info.update(name=match[0][2], type="cuda", source="nvidia-smi+CUDA_VISIBLE_DEVICES",
                                confirmed=False)
                    return info
        except Exception:
            pass
        info.update(name="unknown (no GPU found)", type="unknown", source="none", confirmed=False)
        return info

    def _run_metadata(self):
        """Extra calculation_settings stamps (1.1.5): input identity + real run setup
        (1.1.6: + the calculator's actual head/task)."""
        meta = {"benchmark": self.benchmark,
                "mode": self.mode,
                "dispersion": self._dispersion_info(),
                "calculator": dict(self._calculator_info()),
                "device": self._device_info()}
        if getattr(self, "_inherited_unverified", 0):
            # reactions resumed from a pre-1.1.6 file: their head/task is not known
            meta["calculator"]["unverified_prior_reactions"] = self._inherited_unverified
        meta.update(getattr(self, "_input_meta", {}))
        return meta
    
    def run(self):
        """
        Run the benchmarking calculation based on the specified mode.
        
        Returns:
            str: Path to the results directory
        """
        print(f"Starting {self.mlip_name} Benchmarking in {self.mode} mode")
        
        if self.mode == "basic":
            return self._run_basic()
        else:  # oc20
            return self._run_oc20()
    
    def _load_data(self):
        """Load benchmark data from JSON file."""
        path_json = get_raw_data_path(self.benchmark)
        if not os.path.exists(path_json):
            raise FileNotFoundError(
                f"Data file not found: {path_json}\n"
                f"Please run preprocessing to generate the JSON file."
            )
        
        import hashlib
        from catbench.utils.data_utils import load_catbench_json
        with open(path_json, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        data = load_catbench_json(path_json)
        self._input_meta = {"input_file": os.path.basename(path_json), "input_md5": md5,
                            "n_reactions_input": len(data)}
        # 1.1.8: repair left-handed / zero cells and reactions without a clean slab
        # in memory (raw file untouched); counts are stamped into result.json.
        if self.config.get("input_fixes", True):
            from catbench.adsorption.data.input_fixes import apply_input_fixes
            fixes = apply_input_fixes(data)
            if fixes:
                self._input_meta["input_fixes"] = fixes
                print(f"Input repairs applied (raw file unchanged): {fixes}")
        return data
    
    def _setup_directories(self, mode_suffix=""):
        """Setup output directories."""
        save_directory = get_result_directory(self.mlip_name, mode_suffix=mode_suffix)
        # Always create base directory for result.json
        os.makedirs(save_directory, exist_ok=True)
        # Only create subdirectories if save_files is True
        if self.config.get("save_files", True):
            create_calculation_directories(save_directory)
        return save_directory
    
    def _load_existing_results(self, save_directory):
        """Load existing results if available (automatic restart)."""
        try:
            final_result, gas_energies, gas_energies_single = load_existing_results(
                save_directory, self.mlip_name
            )
        except FileNotFoundError:
            print("Beginning calculation from scratch.")
            final_result, gas_energies, gas_energies_single = {}, {}, {}

        # 1.1.5: refuse to resume a result written with a different dispersion setup
        # (mixing D3-on and D3-off reactions in one result file).
        # 1.1.6: same for a different model head/task. Checked whenever the result file
        # exists, not only when it holds reactions: a run whose reactions all failed still
        # saved gas energies that a resumed run would reuse.
        self._inherited_unverified = 0
        prev_path = os.path.join(save_directory, f"{self.mlip_name}_result.json")
        if os.path.exists(prev_path):
            try:
                with open(prev_path) as f:
                    prev_settings = json.load(f).get("calculation_settings", {}) or {}
            except Exception:
                prev_settings = {}
            prev_disp = prev_settings.get("dispersion")
            cur = {k: v for k, v in self._dispersion_info().items() if k != "calculator_classes"}
            if prev_disp is not None:
                prev = {k: v for k, v in prev_disp.items() if k != "calculator_classes"}
                if prev != cur:
                    raise RuntimeError(
                        f"Existing results in {save_directory} were computed with dispersion "
                        f"{prev}, but this run uses {cur}. Use a different mlip_name (e.g. a "
                        f"'_D3' suffix) or delete the old results.")
            # 1.1.8: results computed on unrepaired input (or with other repairs) must not be
            # mixed with results computed on the repaired input.
            # Compared even when the old file has no settings: a legacy result made on the
            # unrepaired input must not be resumed once repairs apply.
            prev_fix = prev_settings.get("input_fixes")
            cur_fix = self._input_fixes_sig()
            if prev_fix != cur_fix:
                raise RuntimeError(
                        f"Existing results in {save_directory} were computed with input repairs "
                        f"{prev_fix}, but this run applies {cur_fix} (catbench 1.1.8 repairs "
                        f"left-handed cells, zero cells and reactions without a clean slab). "
                        f"Delete or move {save_directory} and start fresh, or pass "
                        f"input_fixes=False to continue on the unrepaired input.")
            prev_calc = prev_settings.get("calculator")
            n_prev = sum(1 for k in final_result if not k.startswith("_") and k != "calculation_settings")
            if prev_calc is None:
                # 1.1.7: a multi-head/multi-task model cannot be resumed from an unstamped
                # result: the old run may have used another head (the 2026-10 hub ran
                # MACE-MH-1 head='oc20', silently omat_pbe). Single-head models keep the
                # 1.1.6 behaviour (resume, reactions marked unverified).
                if self._selects_head() and not self.config.get("allow_unstamped_resume"):
                    raise RuntimeError(
                        f"Existing results in {save_directory} carry no calculator stamp (written "
                        f"before 1.1.6), so it cannot be checked that they used the same model "
                        f"head/task as this run ({self._calculator_info()}). Delete or move "
                        f"{save_directory} and start fresh, or pass allow_unstamped_resume=True "
                        f"if you know the old run used the same head.")
                # Reactions inherited from a pre-1.1.6 run keep "unverified" provenance:
                # the stamp written by this run must not vouch for them.
                self._inherited_unverified = n_prev
                if n_prev:
                    print(f"Note: {n_prev} existing reaction(s) carry no calculator stamp (written "
                          "before 1.1.6); cannot check that they used the same model head/task as "
                          "this run. They stay marked as unverified in the result file.")
            else:
                prev_calc = dict(prev_calc)
                self._inherited_unverified = int(prev_calc.pop("unverified_prior_reactions", 0) or 0)
                if prev_calc != self._calculator_info():
                    raise RuntimeError(
                        f"Existing results in {save_directory} were computed with calculator "
                        f"{prev_calc}, but this run uses {self._calculator_info()}. Use a different "
                        f"mlip_name or delete the old results.")

        # Structure-reuse cache (slab + adslab + single-point) — restart-safe
        # sibling file, loaded independently of the result file so an interrupted
        # run resumes without re-relaxing already-seen structures.
        structure_cache = {}
        slab_path = os.path.join(save_directory, f"{self.mlip_name}_structure_cache.json")
        if os.path.exists(slab_path):
            try:
                with open(slab_path) as f:
                    structure_cache = json.load(f)
            except Exception:
                structure_cache = {}
            # Cached relaxations are valid only for the settings that produced them.
            # If the run's relaxation settings changed, discard the cache so
            # structures are re-relaxed instead of silently reusing stale results.
            stored = structure_cache.get("__relax_config__")
            current = self._relax_sig()
            # Caches written by <=1.1.4 carry the 4-item signature without the
            # dispersion entry. They were written without catbench-attached D3 only if
            # the run had none, so keep them when this run has none either (resuming
            # an interrupted 1.1.4 run must not re-relax every slab).
            no_fix = self._input_fixes_sig() is None   # 1.1.8 repairs change the input
            if (isinstance(stored, list) and len(stored) == 4 and stored == current[:4]
                    and self._dispersion_info().get("method") == "none" and no_fix):
                stored = current
            # Caches written by 1.1.5 carry no calculator entry; keep them when the rest
            # matches, like the result file itself (which cannot be checked either).
            if (isinstance(stored, list) and len(stored) == 5 and stored == current[:5] and no_fix
                    and (not self._selects_head() or self.config.get("allow_unstamped_resume"))):
                stored = current
            # Caches written by 1.1.6/1.1.7 carry no repair entry; keep them only when this
            # run repairs nothing (the input they were relaxed from is the same).
            if isinstance(stored, list) and len(stored) == 6 and stored == current[:6] and no_fix:
                stored = current
            if stored != current:
                if structure_cache:
                    print("Relaxation settings changed since the structure cache "
                          "was written; discarding cache and recomputing.")
                structure_cache = {}
        return final_result, gas_energies, gas_energies_single, structure_cache
    
    def _run_basic(self):
        """Run basic benchmarking mode (full features with multiple calculators)."""
        ref_data = self._load_data()
        save_directory = self._setup_directories()
        final_result, gas_energies, gas_energies_single, structure_cache = self._load_existing_results(save_directory)
        failed = {}

        print("Starting calculations...")
        for index, key in enumerate(ref_data):
            # Skip if already calculated
            if key in final_result:
                print(f"Skipping already calculated {key}")
                continue

            # Clean up any incomplete attempts (only if save_files is True)
            if self.config.get("save_files", True):
                log_path = f"{save_directory}/log/{key}"
                traj_path = f"{save_directory}/traj/{key}"
                if os.path.exists(log_path):
                    shutil.rmtree(log_path)
                    print(f"Removed existing log directory for {key}")
                if os.path.exists(traj_path):
                    shutil.rmtree(traj_path)
                    print(f"Removed existing trajectory directory for {key}")
            
            try:
                print(f"[{index+1}/{len(ref_data)}] {key}")
                result = self._process_reaction_basic(key, ref_data[key], save_directory, gas_energies, gas_energies_single, structure_cache)
                final_result[key] = result["reaction_result"]

                # Save results every save_step calculations
                if len(final_result) % self.config["save_step"] == 0:
                    print(f"Saving results at {len(final_result)} calculations...")
                    self._save_results_basic(save_directory, final_result, gas_energies, gas_energies_single, structure_cache, failed)

            except Exception as e:
                print(f"Error occurred while processing {key}: {str(e)}")
                print("Skipping to next reaction...")
                failed[key] = {"error": repr(e), "stage": getattr(self, "_stage", "unknown"),
                               "traceback": traceback.format_exc()[-2000:]}
                continue

        # Final save to ensure all results are saved
        print(f"Final save: {len(final_result)} total calculations")
        self._save_results_basic(save_directory, final_result, gas_energies, gas_energies_single, structure_cache, failed)

        self._print_failure_summary(final_result, failed)
        print(f"{self.mlip_name} Benchmarking Finish")
        return save_directory

    def _print_failure_summary(self, final_result, failed):
        """End-of-run summary. A run with failures still finishes, so say it loudly."""
        import collections
        print(f"{len(final_result)} succeeded, {len(failed)} failed")
        if failed:
            by_stage = collections.Counter(v.get("stage", "unknown") for v in failed.values())
            print("WARNING: " + f"{len(failed)} reaction(s) FAILED and are missing from the results "
                  f"(by stage: {dict(by_stage)}). They are listed under '_failures' in the result file; "
                  f"analysis reports them in the 'Coverage' sheet.")
            print(f"Failed reactions: {list(failed.keys())}")
    
    def _process_reaction_basic(self, key, reaction_data, save_directory, gas_energies, gas_energies_single, structure_cache):
        """
        Process a single adsorption reaction in basic mode.
        
        Args:
            key: Unique reaction identifier
            reaction_data: Dictionary containing reaction information
            save_directory: Path to save intermediate results
            gas_energies: Pre-computed gas phase energies
            gas_energies_single: Single point gas energies
            
        Returns:
            dict: Processing result containing reaction outcomes and calculations
        """
        self._stage = "input"
        # 1.1.6: say why instead of KeyError('star') deep in the single-point loop.
        if "star" not in reaction_data.get("raw", {}):
            raise ValueError(
                f"Reaction {key} has no clean-slab ('star') structure. CatBench measures "
                "adsorption relative to a clean surface; adsorbate-to-adsorbate steps such as "
                "'C* + 0.5H2(g) -> CH*' are not supported.")
        # Get adsorbate indices from data - moved here for early access
        if "adsorbate_indices" not in reaction_data:
            raise KeyError(f"Missing 'adsorbate_indices' key in data for reaction {key}. "
                          "Please re-run preprocessing to generate adsorbate indices.")
        adsorbate_indices = reaction_data["adsorbate_indices"]
        self._stage = "setup"
        
        # Initialize result structure
        result = {
            "reference": {
                "ads_eng": reaction_data["ref_ads_eng"]
            }
        }
        
        # Add reference energies
        for structure in reaction_data["raw"]:
            if "gas" not in str(structure):
                result["reference"][f"{structure}_tot_eng"] = reaction_data["raw"][structure]["energy_ref"]
        
        # Add adsorbate indices right after reference
        result["adsorbate_indices"] = adsorbate_indices
        
        # Add single-point calculation using first calculator
        ads_energy_single = 0
        slab_energy_single = None
        adslab_energy_single = None
        
        for structure in reaction_data["raw"]:
            if "gas" not in str(structure):
                self._stage = f"single_point:{'slab' if structure == 'star' else 'adslab'}"
                POSCAR_str = reaction_data["raw"][structure]["atoms"]
                if structure == "star":
                    # Single-point clean-slab energy is frame-invariant -> cache &
                    # reuse across frame-equivalent slabs (key tagged '|sp', calc[0]).
                    sp_key = f"{reuse_key(POSCAR_str, reaction_data['raw'][structure].get('energy_ref'))}|sp"
                    if self.config.get("structure_cache", True) and sp_key in structure_cache:
                        energy_calculated = structure_cache[sp_key]
                    else:
                        energy_calculated = energy_cal_single(self.calculators[0], POSCAR_str)
                        if self.config.get("structure_cache", True):
                            structure_cache[sp_key] = energy_calculated
                    slab_energy_single = energy_calculated
                else:
                    energy_calculated = energy_cal_single(self.calculators[0], POSCAR_str)
                    adslab_energy_single = energy_calculated
                ads_energy_single += energy_calculated * reaction_data["raw"][structure]["stoi"]
            else:  # Gas molecule - use single point
                self._stage = f"single_point:gas:{structure}"
                gas_tag = structure  # Simplified: no suffix for single point
                if gas_tag in gas_energies_single:
                    ads_energy_single += gas_energies_single[gas_tag] * reaction_data["raw"][structure]["stoi"]
                else:
                    print(f"{gas_tag} single point calculating")
                    gas_atoms = reaction_data["raw"][structure]["atoms"]
                    # Remove calculator if it exists to prevent deepcopy issues
                    if hasattr(gas_atoms, 'calc'):
                        gas_atoms.calc = None
                    # Now use energy_cal_single which will deepcopy safely
                    gas_energy = energy_cal_single(self.calculators[0], gas_atoms)
                    gas_energies_single[gas_tag] = gas_energy
                    ads_energy_single += gas_energy * reaction_data["raw"][structure]["stoi"]
        
        result["single_calculation"] = {
            "ads_eng": ads_energy_single,
            "slab_tot_eng": slab_energy_single,
            "adslab_tot_eng": adslab_energy_single,
        }
        
        # Setup paths (conditionally based on save_files)
        if self.config.get("save_files", True):
            traj_path = f"{save_directory}/traj/{key}"
            log_path = f"{save_directory}/log/{key}"
            os.makedirs(traj_path, exist_ok=True)
            os.makedirs(log_path, exist_ok=True)
        else:
            traj_path = None
            log_path = None
        
        POSCAR_star = reaction_data["raw"]["star"]["atoms"]

        # Initialize tracking arrays
        informs = {
            "ads_eng": [],
            "slab_max_disp": [],
            "slab_pos_mae": [],
            "slab_pos_rmsd": [],
            "adslab_max_disp": [],
            "adslab_pos_mae": [],
            "adslab_pos_rmsd": [],
            "slab_seed": [],
            "ads_seed": []
        }
        
        time_total_slab = 0
        time_total_ads = 0
        time_consumed = 0
        steps_total_slab = 0
        steps_total_ads = 0
        
        # Precompute the seed-independent reuse_key per non-gas structure ONCE.
        # The geometry fingerprint is O(n_atoms^2) and identical across seeds, so
        # computing it inside the seed loop would repeat it (n_seeds - 1)x.
        reuse_keys = {
            s: reuse_key(reaction_data["raw"][s]["atoms"],
                         reaction_data["raw"][s].get("energy_ref"))
            for s in reaction_data["raw"] if "gas" not in str(s)
        }

        # Run calculations for each calculator
        for i in range(len(self.calculators)):
            ads_energy_calc = 0
            
            # Store initial and final structures for analysis
            slab_initial = None
            slab_final = None
            adslab_initial = None
            adslab_final = None
            # Adslab reuse bookkeeping (mirrors the clean-slab cache)
            adslab_cache_key = None
            adslab_cached = False
            cached_max_bond_change = None
            cached_substrate_disp = None

            for structure in reaction_data["raw"]:
                if "gas" not in str(structure) and structure == "star":
                    self._stage = "relax:slab"
                    # Clean slab: relax once per (geometry+fix, seed) and reuse the
                    # result for every frame-equivalent slab (energy + displacement
                    # are frame-invariant -> identical result, pure speedup).
                    POSCAR_str = reaction_data["raw"][structure]["atoms"]
                    fixed_indices = get_fixed_indices(POSCAR_str)
                    slab_key = f"{reuse_keys[structure]}_{i}th"
                    cached = structure_cache.get(slab_key) if self.config.get("structure_cache", True) else None
                    if cached is not None:
                        slab_energy = cached["slab_tot_eng"]
                        slab_steps = cached["slab_steps"]
                        slab_displacement_stats = {
                            "max_disp": cached["slab_max_disp"],
                            "mae_mobile": cached["slab_pos_mae"],
                            "rmsd_mobile": cached["slab_pos_rmsd"],
                        }
                        slab_energy_change = cached["slab_energy_change"]
                        slab_time = 0.0  # cache hit: no relaxation performed
                        slab_initial = POSCAR_str.copy()
                        slab_final = POSCAR_str.copy()  # placeholder (unused downstream)
                    else:
                        (
                            energy_calculated,
                            steps_calculated,
                            CONTCAR_calculated,
                            time_calculated,
                            energy_change,
                        ) = energy_cal(
                            self.calculators[i], POSCAR_str,
                            self.config["f_crit_relax"], self.config["n_crit_relax"],
                            self.config["damping"], fixed_indices, self.config["optimizer"],
                            f"{log_path}/{structure}_{i}.txt" if log_path else None,
                            f"{traj_path}/{structure}_{i}" if traj_path else None,
                        )
                        slab_steps = steps_calculated
                        slab_displacement_stats = calc_displacement(POSCAR_str, CONTCAR_calculated, fixed_indices)
                        slab_energy = energy_calculated
                        slab_time = time_calculated
                        slab_energy_change = energy_change
                        slab_initial = POSCAR_str.copy()
                        slab_final = CONTCAR_calculated.copy()
                        if self.config.get("structure_cache", True):
                            structure_cache[slab_key] = {
                                "slab_tot_eng": slab_energy, "slab_steps": slab_steps,
                                "slab_max_disp": slab_displacement_stats["max_disp"],
                                "slab_pos_mae": slab_displacement_stats["mae_mobile"],
                                "slab_pos_rmsd": slab_displacement_stats["rmsd_mobile"],
                                "slab_energy_change": slab_energy_change,
                            }
                    ads_energy_calc += slab_energy * reaction_data["raw"][structure]["stoi"]
                    time_consumed += slab_time
                    if cached is None:
                        # Only actual relaxations count toward efficiency totals, so
                        # time_per_step stays consistent whether or not the slab was
                        # reused (a cache hit did 0 work: 0 time AND 0 steps).
                        time_total_slab += slab_time
                        steps_total_slab += slab_steps

                elif "gas" not in str(structure):  # adslab
                    self._stage = "relax:adslab"
                    # Relax once per (geometry+fix, adsorbate_indices, seed) and reuse
                    # the result for every identical adslab. Same machinery as the clean
                    # slab; the key also pins adsorbate_indices because the adslab metrics
                    # (bond change, substrate displacement) depend on which atoms are the
                    # adsorbate. The relaxed-energy and the frame-invariant metrics are
                    # identical for an identical adslab -> same result, pure speedup.
                    POSCAR_str = reaction_data["raw"][structure]["atoms"]
                    fixed_indices = get_fixed_indices(POSCAR_str)
                    adslab_cache_key = f"ads:{reuse_keys[structure]}|{adsorbate_indices}_{i}th"
                    cached = structure_cache.get(adslab_cache_key) if self.config.get("structure_cache", True) else None
                    if cached is not None:
                        ads_energy = cached["adslab_tot_eng"]
                        ads_step = cached["adslab_steps"]
                        ads_energy_change = cached["adslab_energy_change"]
                        ads_displacement_stats = {
                            "max_disp": cached["adslab_max_disp"],
                            "mae_mobile": cached["adslab_pos_mae"],
                            "rmsd_mobile": cached["adslab_pos_rmsd"],
                        }
                        cached_max_bond_change = cached["max_bond_change"]
                        cached_substrate_disp = cached["substrate_displacement"]
                        ads_time = 0.0  # cache hit: no relaxation performed
                        adslab_cached = True
                        ads_energy_calc += ads_energy * reaction_data["raw"][structure]["stoi"]
                    else:
                        (
                            energy_calculated,
                            steps_calculated,
                            CONTCAR_calculated,
                            time_calculated,
                            energy_change,
                        ) = energy_cal(
                            self.calculators[i], POSCAR_str,
                            self.config["f_crit_relax"], self.config["n_crit_relax"],
                            self.config["damping"], fixed_indices, self.config["optimizer"],
                            f"{log_path}/{structure}_{i}.txt" if log_path else None,
                            f"{traj_path}/{structure}_{i}" if traj_path else None,
                        )
                        ads_energy_calc += energy_calculated * reaction_data["raw"][structure]["stoi"]
                        time_consumed += time_calculated
                        ads_step = steps_calculated
                        ads_displacement_stats = calc_displacement(POSCAR_str, CONTCAR_calculated, fixed_indices)
                        ads_energy = energy_calculated
                        ads_time = time_calculated
                        ads_energy_change = energy_change
                        time_total_ads += time_calculated
                        steps_total_ads += steps_calculated
                        adslab_initial = POSCAR_str.copy()
                        adslab_final = CONTCAR_calculated.copy()

                else:  # Gas molecule
                    self._stage = f"relax:gas:{structure}"
                    gas_tag = f"{structure}_{i}th"
                    if gas_tag in gas_energies:
                        ads_energy_calc += gas_energies[gas_tag] * reaction_data["raw"][structure]["stoi"]
                    else:
                        print(f"{gas_tag} calculating")
                        if self.config.get("save_files", True):
                            gas_CONTCAR, gas_energy = energy_cal_gas(
                                self.calculators[i],
                                reaction_data["raw"][structure]["atoms"],
                                self.config["f_crit_relax"],
                                f"{save_directory}/gases/POSCARs/POSCAR_{gas_tag}",
                                self.config["optimizer"],
                                f"{save_directory}/gases/log/{gas_tag}.txt",
                                f"{save_directory}/gases/traj/{gas_tag}",
                            )
                            write(f"{save_directory}/gases/CONTCARs/CONTCAR_{gas_tag}", gas_CONTCAR)
                        else:
                            gas_CONTCAR, gas_energy = energy_cal_gas(
                                self.calculators[i],
                                reaction_data["raw"][structure]["atoms"],
                                self.config["f_crit_relax"],
                                None,  # No save path
                                self.config["optimizer"],
                                None,  # No log path
                                None,  # No trajectory path
                            )
                        gas_energies[gas_tag] = gas_energy
                        ads_energy_calc += gas_energy * reaction_data["raw"][structure]["stoi"]
            
            # Calculate bond change and substrate displacement
            max_bond_change = 0.0
            substrate_disp = 0.0

            if adslab_cached:
                # Reused adslab: both metrics are frame-invariant functions of
                # (adslab_initial, adslab_final, adsorbate_indices), so the cached
                # values are exactly what a fresh relaxation would reproduce.
                max_bond_change = cached_max_bond_change
                substrate_disp = cached_substrate_disp
            elif adslab_initial is not None and adslab_final is not None and adsorbate_indices:
                # Calculate max bond change for adsorbate
                max_bond_change = self._calculate_max_bond_change(
                    adslab_initial, adslab_final, adsorbate_indices
                )

                # Calculate substrate displacement in adslab
                if slab_initial is not None and slab_final is not None:
                    substrate_disp = self._calculate_substrate_displacement(
                        slab_initial, slab_final, adslab_initial, adslab_final, adsorbate_indices
                    )

                # Store the full adslab result so an identical adslab (same seed) reuses
                # it instead of relaxing again.
                if adslab_cache_key is not None and self.config.get("structure_cache", True):
                    structure_cache[adslab_cache_key] = {
                        "adslab_tot_eng": ads_energy,
                        "adslab_steps": ads_step,
                        "adslab_energy_change": ads_energy_change,
                        "adslab_max_disp": ads_displacement_stats["max_disp"],
                        "adslab_pos_mae": ads_displacement_stats["mae_mobile"],
                        "adslab_pos_rmsd": ads_displacement_stats["rmsd_mobile"],
                        "max_bond_change": max_bond_change,
                        "substrate_displacement": substrate_disp,
                    }
            
            # Store results for this calculator
            result[f"{i}"] = {
                "ads_eng": ads_energy_calc,
                "slab_tot_eng": slab_energy,
                "adslab_tot_eng": ads_energy,
                # Slab displacement metrics
                "slab_max_disp": slab_displacement_stats["max_disp"],
                "slab_pos_mae": slab_displacement_stats["mae_mobile"],
                "slab_pos_rmsd": slab_displacement_stats["rmsd_mobile"],
                # Adslab displacement metrics  
                "adslab_max_disp": ads_displacement_stats["max_disp"],
                "adslab_pos_mae": ads_displacement_stats["mae_mobile"],
                "adslab_pos_rmsd": ads_displacement_stats["rmsd_mobile"],
                # Include: Bond change and substrate displacement
                "max_bond_change": max_bond_change,
                "substrate_displacement": substrate_disp,
                # Energy changes
                "slab_energy_change": slab_energy_change,
                "adslab_energy_change": ads_energy_change,
                # Timing and steps
                "slab_time": slab_time,
                "adslab_time": ads_time,
                "slab_steps": slab_steps,
                "adslab_steps": ads_step,
            }
            
            # Collect data for seed analysis
            informs["ads_eng"].append(ads_energy_calc)
            informs["slab_max_disp"].append(slab_displacement_stats["max_disp"])
            informs["slab_pos_mae"].append(slab_displacement_stats["mae_mobile"])
            informs["slab_pos_rmsd"].append(slab_displacement_stats["rmsd_mobile"])
            informs["adslab_max_disp"].append(ads_displacement_stats["max_disp"])
            informs["adslab_pos_mae"].append(ads_displacement_stats["mae_mobile"])
            informs["adslab_pos_rmsd"].append(ads_displacement_stats["rmsd_mobile"])
            informs["slab_seed"].append(slab_energy)
            informs["ads_seed"].append(ads_energy)
        
        # Analyze seed variations (for analysis stage)
        ads_med_index, ads_med_eng = find_median_index(informs["ads_eng"])
        slab_seed_range = np.max(np.array(informs["slab_seed"])) - np.min(np.array(informs["slab_seed"]))
        ads_seed_range = np.max(np.array(informs["ads_seed"])) - np.min(np.array(informs["ads_seed"]))
        ads_eng_seed_range = np.max(np.array(informs["ads_eng"])) - np.min(np.array(informs["ads_eng"]))
        
        # Anomaly detection performed in analysis phase
        
        # Calculate efficiency metrics
        total_time = time_total_slab + time_total_ads
        total_steps = steps_total_slab + steps_total_ads
        
        # Get adslab atoms count for weighted average
        adslab_key = [key for key in reaction_data["raw"].keys() if "star" in key and key != "star"][0]
        adslab_atoms = len(reaction_data["raw"][adslab_key]["atoms"])
        slab_atoms = len(POSCAR_star)
        
        # Weighted average: total_atom_steps = slab_steps * slab_atoms + ads_steps * ads_atoms
        total_atom_steps = steps_total_slab * slab_atoms + steps_total_ads * adslab_atoms
        step_weighted_atoms = total_atom_steps / total_steps if total_steps > 0 else 0
        
        # Final summary
        result["final"] = {
            "ads_eng_median": ads_med_eng,
            "median_num": ads_med_index,
            "slab_max_disp": np.max(np.array(informs["slab_max_disp"])),
            "adslab_max_disp": np.max(np.array(informs["adslab_max_disp"])),
            "slab_seed_range": slab_seed_range,
            "ads_seed_range": ads_seed_range,
            "ads_eng_seed_range": ads_eng_seed_range,
            "time_total_slab": time_total_slab,
            "time_total_adslab": time_total_ads,
            "steps_total_slab": steps_total_slab,
            "steps_total_adslab": steps_total_ads,
            "step_weighted_atoms": step_weighted_atoms,  # Step-weighted average atom count
            "time_per_step": total_time / total_steps if total_steps > 0 else 0,
            "time_per_step_per_atom": total_time / total_atom_steps if total_atom_steps > 0 else 0,  # Weighted average
        }
        
        return {"reaction_result": result, "time_consumed": time_consumed}
    
    def _run_oc20(self):
        """Run OC20 benchmarking mode (adsorbate-only calculations)."""
        ref_data = self._load_data()
        save_directory = self._setup_directories()
        final_result, _, _, _ = self._load_existing_results(save_directory)  # gas/slab caches unused for OC20
        failed = {}

        print("Starting calculations...")
        for index, key in enumerate(ref_data):
            # Skip if already calculated
            if key in final_result:
                print(f"Skipping already calculated {key}")
                continue

            try:
                print(f"[{index+1}/{len(ref_data)}] {key}")
                result = self._process_reaction_oc20(key, ref_data[key], save_directory)
                final_result[key] = result["reaction_result"]

                # Save results every save_step calculations
                if len(final_result) % self.config["save_step"] == 0:
                    print(f"Saving results at {len(final_result)} calculations...")
                    self._save_results_oc20(save_directory, final_result, failed)

            except Exception as e:
                print(f"Error occurred while processing {key}: {str(e)}")
                print("Skipping to next reaction...")
                failed[key] = {"error": repr(e), "stage": getattr(self, "_stage", "unknown"),
                               "traceback": traceback.format_exc()[-2000:]}
                continue

        # Final save to ensure all results are saved
        print(f"Final save: {len(final_result)} total calculations")
        self._save_results_oc20(save_directory, final_result, failed)

        self._print_failure_summary(final_result, failed)
        print(f"{self.mlip_name} Benchmarking Finish")
        return save_directory
    
    def _process_reaction_oc20(self, key, reaction_data, save_directory):
        """Process a single reaction in OC20 mode."""
        self._stage = "oc20"
        result = {
            "reference": {
                "ads_eng": reaction_data["ref_ads_eng"]
            }
        }
        
        # Add reference energies (only adslab, no gas)
        for structure in reaction_data["raw"]:
            if "gas" not in str(structure):
                result["reference"][f"{structure}_tot_eng"] = reaction_data["raw"][structure]["energy_ref"]
        
        # Add single-point calculation using first calculator (only adslab)
        ads_energy_single = 0
        
        for structure in reaction_data["raw"]:
            if "gas" not in str(structure) and structure != "star":
                POSCAR_str = reaction_data["raw"][structure]["atoms"]
                energy_calculated = energy_cal_single(self.calculators[0], POSCAR_str)
                ads_energy_single = energy_calculated
        
        result["single_calculation"] = {
            "ads_eng": ads_energy_single,
        }
        
        # Setup paths (conditionally based on save_files)
        if self.config.get("save_files", True):
            traj_path = f"{save_directory}/traj/{key}"
            log_path = f"{save_directory}/log/{key}"
            os.makedirs(traj_path, exist_ok=True)
            os.makedirs(log_path, exist_ok=True)
        else:
            traj_path = None
            log_path = None
        
        POSCAR_star = reaction_data["raw"]["star"]["atoms"]

        # Get adsorbate indices from data
        if "adsorbate_indices" not in reaction_data:
            raise KeyError(f"Missing 'adsorbate_indices' key in data for reaction {key}. "
                          "Please re-run preprocessing to generate adsorbate indices.")
        adsorbate_indices = reaction_data["adsorbate_indices"]
        
        informs = {
            "ads_eng": [],
            "adslab_max_disp": [],
            "adslab_pos_mae": [],
            "adslab_pos_rmsd": []
        }
        
        time_consumed = 0
        time_total_ads = 0
        steps_total_ads = 0
        
        for i in range(len(self.calculators)):
            for structure in reaction_data["raw"]:
                if "gas" not in str(structure) and structure != "star":
                    POSCAR_str = reaction_data["raw"][structure]["atoms"]
                    fixed_indices = get_fixed_indices(POSCAR_str)
                    (
                        ads_energy,
                        steps_calculated,
                        CONTCAR_calculated,
                        time_calculated,
                        ads_energy_change,
                    ) = energy_cal(
                        self.calculators[i],
                        POSCAR_str,
                        self.config["f_crit_relax"],
                        self.config["n_crit_relax"],
                        self.config["damping"],
                        fixed_indices,
                        self.config["optimizer"],
                        f"{log_path}/{structure}_{i}.txt" if log_path else None,
                        f"{traj_path}/{structure}_{i}" if traj_path else None,
                    )
                    time_consumed += time_calculated

                    ads_step = steps_calculated
                    ads_displacement_stats = calc_displacement(POSCAR_str, CONTCAR_calculated, fixed_indices)
                    ads_time = time_calculated
                    time_total_ads += time_calculated
                    steps_total_ads += steps_calculated
            
            # Anomaly detection handled in analysis phase
            
            result[f"{i}"] = {
                "ads_eng": ads_energy,
                # Adslab displacement metrics
                "adslab_max_disp": ads_displacement_stats["max_disp"],
                "adslab_pos_mae": ads_displacement_stats["mae_mobile"],
                "adslab_pos_rmsd": ads_displacement_stats["rmsd_mobile"],
                # Energy changes
                "adslab_energy_change": ads_energy_change,
                # Timing and steps
                "adslab_time": ads_time,
                "adslab_steps": ads_step,
            }
            
            informs["ads_eng"].append(ads_energy)
            informs["adslab_max_disp"].append(ads_displacement_stats["max_disp"])
            informs["adslab_pos_mae"].append(ads_displacement_stats["mae_mobile"])
            informs["adslab_pos_rmsd"].append(ads_displacement_stats["rmsd_mobile"])
        
        ads_med_index, ads_med_eng = find_median_index(informs["ads_eng"])
        ads_eng_seed_range = np.max(np.array(informs["ads_eng"])) - np.min(np.array(informs["ads_eng"]))
        
        # Anomaly detection performed in analysis phase
        
        # Calculate efficiency metrics for OC20 mode
        # Get adslab atoms count (since we only calculate adslab in OC20 mode)
        adslab_key = [key for key in reaction_data["raw"].keys() if "star" in key and key != "star"][0]
        adslab_atoms = len(reaction_data["raw"][adslab_key]["atoms"])
        
        result["final"] = {
            "ads_eng_median": ads_med_eng,
            "median_num": ads_med_index,
            "adslab_max_disp": np.max(np.array(informs["adslab_max_disp"])),
            "ads_eng_seed_range": ads_eng_seed_range,
            "time_total_adslab": time_total_ads,
            "steps_total_adslab": steps_total_ads,
            "step_weighted_atoms": adslab_atoms,  # In OC20 mode, only adslab is calculated
            "time_per_step": time_total_ads / steps_total_ads if steps_total_ads > 0 else 0,
            "time_per_step_per_atom": time_total_ads / (steps_total_ads * adslab_atoms) if steps_total_ads > 0 else 0,  # Use actual adslab atom count
        }
        
        return {"reaction_result": result, "time_consumed": time_consumed}
    
    def _save_results_basic(self, save_directory, final_result, gas_energies, gas_energies_single, structure_cache, failures=None):
        """Save results for basic mode."""
        calculation_settings = get_calculation_settings(self.config)
        calculation_settings.update(self._run_metadata())
        save_calculation_results(
            save_directory, self.mlip_name,
            final_result, gas_energies, gas_energies_single,
            calculation_settings, failures=failures
        )
        # Persist the slab-relaxation cache as a restart-safe sibling file (1.1.1),
        # mirroring the gas-cache persistence discipline.
        # Stamp the relaxation settings so a later run with different settings
        # invalidates the cache instead of reusing stale relaxations.
        structure_cache["__relax_config__"] = self._relax_sig()
        # Atomic write: a kill mid-write (e.g. SLURM walltime) must not truncate
        # the cache and lose restart-safety. Write to a temp file then rename.
        structure_cache_path = os.path.join(save_directory, f"{self.mlip_name}_structure_cache.json")
        tmp_path = structure_cache_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(structure_cache, f, cls=NumpyEncoder)
        os.replace(tmp_path, structure_cache_path)

    def _save_results_oc20(self, save_directory, final_result, failures=None):
        """Save results for OC20 mode."""
        calculation_settings = get_calculation_settings(self.config)
        calculation_settings.update(self._run_metadata())
        save_calculation_results(
            save_directory, self.mlip_name,
            final_result, calculation_settings=calculation_settings,
            failures=failures
        )
    
    def _calculate_max_bond_change(self, initial_atoms, final_atoms, adsorbate_indices):
        """
        Calculate maximum bond length change percentage for adsorbate atoms.
        
        Args:
            initial_atoms: Initial ASE Atoms object
            final_atoms: Final ASE Atoms object after relaxation
            adsorbate_indices: List of indices for adsorbate atoms
            
        Returns:
            float: Maximum bond length change percentage, or 0 if no bonds found
        """
        if not adsorbate_indices:
            return 0.0
            
        max_change_pct = 0.0
        n_substrate_atoms = len(initial_atoms) - len(adsorbate_indices)
        
        # Get chemical bond cutoff and ensure it's saved in config
        cutoff = self.config.get("chemical_bond_cutoff", get_default("chemical_bond_cutoff", CALCULATION_DEFAULTS))
        self.config["chemical_bond_cutoff"] = cutoff
        
        for ads_idx in adsorbate_indices:
            # Find neighbors within cutoff distance
            
            for partner_idx in range(len(initial_atoms)):
                if partner_idx == ads_idx:
                    continue
                    
                # Calculate distances with PBC
                dist_initial = initial_atoms.get_distance(ads_idx, partner_idx, mic=True)
                dist_final = final_atoms.get_distance(ads_idx, partner_idx, mic=True)
                
                # Only consider if within cutoff in either initial or final
                if dist_initial <= cutoff or dist_final <= cutoff:
                    if dist_initial > 0:  # Avoid division by zero
                        change_pct = abs(dist_final - dist_initial) / dist_initial * 100
                        max_change_pct = max(max_change_pct, change_pct)
        
        return max_change_pct
    
    def _calculate_substrate_displacement(self, slab_initial, slab_final, adslab_initial, adslab_final, adsorbate_indices):
        """
        Calculate maximum substrate atom displacement in adslab.
        
        Args:
            slab_initial: Initial slab ASE Atoms object
            slab_final: Final slab ASE Atoms object after relaxation
            adslab_initial: Initial adslab ASE Atoms object
            adslab_final: Final adslab ASE Atoms object after relaxation
            adsorbate_indices: List of indices for adsorbate atoms
            
        Returns:
            float: Maximum substrate displacement in Angstroms
        """
        # NOTE: this metric depends ONLY on the adslab (initial vs final) and
        # adsorbate_indices -- slab_initial/slab_final are intentionally unused.
        # The adslab cache relies on this: a cached substrate_displacement is
        # reused for any reaction with an identical adslab regardless of its clean
        # slab. Do not start using the slab args here without revisiting that cache.
        # Substrate atoms are all non-adsorbate atoms, indexed in the adslab
        # space (not the slab space) so they are correct even when adsorbate
        # indices are not strictly trailing.
        substrate_indices = [i for i in range(len(adslab_initial)) if i not in adsorbate_indices]
        if not substrate_indices:
            return 0.0

        # Use ASE's minimum-image convention so displacements are correct for
        # non-orthogonal cells (e.g. hexagonal fcc(111)/hcp) and wrapped atoms.
        diffs = (adslab_final.get_positions()[substrate_indices]
                 - adslab_initial.get_positions()[substrate_indices])
        mic_diffs, _ = find_mic(diffs, adslab_initial.cell, adslab_initial.pbc)
        return float(np.linalg.norm(mic_diffs, axis=1).max())
 