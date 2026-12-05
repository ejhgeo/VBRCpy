"""
Parallel processing support for large-scale Bayesian inversion.

Provides a worker function and dispatch logic for multiprocessing.
Each location is processed independently, so the workload is
embarrassingly parallel.

Large shared arrays (sweep grids, priors, sweep vectors) are passed to
workers via a Pool initializer so they are inherited at fork time
(copy-on-write) instead of being pickled into every task tuple.  This
keeps per-task pickle size to ~200 bytes regardless of sweep dimensions.
"""

import numpy as np
from collections import defaultdict
from typing import Callable, Dict, Any, Tuple, Optional, List

from .probability import probability_distributions
from .prior import make_param_grid, prep_gs_lognormal, prior_model_probs
from .fitting import extract_ml_estimates
from .prior import MeltFractionPrior, TemperaturePrior


# ---------------------------------------------------------------------------
# Worker-global shared data  (populated by _init_worker at fork time)
# ---------------------------------------------------------------------------
_shared: Dict[str, Any] = {}


def _init_worker(shared_data: Dict[str, Any]) -> None:
    """Store shared arrays as module globals in each worker process."""
    global _shared
    _shared = shared_data


# ---------------------------------------------------------------------------
# Pre-computation helpers
# ---------------------------------------------------------------------------

def precompute_depth_averaged_sweep(
    sweep: Dict[str, Any],
    anelastic_method: str,
    z_range: Tuple[float, float],
) -> Dict[str, Any]:
    """
    Pre-compute depth-averaged Vs/Q/Eta grids for a given z-range.

    Returns a lightweight dict with only the arrays needed for fitting
    (no mutation of the original sweep).
    """
    z = sweep['z']
    depth_range_m = np.array(z_range) * 1e3
    z_inds = np.where((z >= depth_range_m[0]) & (z <= depth_range_m[1]))[0]

    if len(z_inds) == 0:
        sweep_zmin_km = z.min() / 1e3
        sweep_zmax_km = z.max() / 1e3
        raise ValueError(
            f"No sweep depths fall within the observation depth range "
            f"({z_range[0]:.0f}\u2013{z_range[1]:.0f} km). "
            f"The sweep covers {sweep_zmin_km:.0f}\u2013{sweep_zmax_km:.0f} km."
        )

    box = sweep['Box'][anelastic_method]
    result = {
        'meanVs': np.mean(box['meanVs'][:, :, :, z_inds], axis=3),
        'meanQ': np.mean(box['meanQ'][:, :, :, z_inds], axis=3),
    }
    if 'meanEta' in box:
        result['meanEta'] = np.mean(box['meanEta'][:, :, :, z_inds], axis=3)
    return result


def precompute_prior(
    sweep: Dict[str, Any],
    grain_size_prior,
    zero_melt: bool = False,
    t_prior_mean_C: Optional[float] = None,
    t_prior_std_C: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build the prior probability grid (same for every location).

    Parameters
    ----------
    zero_melt : bool
        If True, sharply suppress melt (phi peaked at 0).
    t_prior_mean_C : float, optional
        Mean temperature (°C) for a Gaussian T prior at a given depth.
    t_prior_std_C : float, optional
        Std dev (°C) for the Gaussian T prior.

    Returns (prior_statevars, params) without mutating sweep.
    """
    # Work on copies so the original sweep is not mutated
    sweep_copy = {
        k: (v.copy() if isinstance(v, np.ndarray) else v)
        for k, v in sweep.items()
        if k != 'Box'
    }
    sweep_copy['Box'] = sweep['Box']  # read-only reference is fine

    params = make_param_grid(sweep_copy['state_names'], sweep_copy)

    if grain_size_prior.gs_mean is not None:
        params['gs_mean'] = grain_size_prior.gs_mean
    if grain_size_prior.gs_std is not None:
        params['gs_std'] = grain_size_prior.gs_std
    if grain_size_prior.gs_pdf_type is not None:
        params['gs_pdf_type'] = grain_size_prior.gs_pdf_type

    # Apply zero-melt phi prior if requested
    if zero_melt:
        params['phi_pdf_type'] = 'normal'
        params['phi_mean'] = 0.0
        params['phi_std'] = 0.001

    # Apply temperature prior if requested
    if t_prior_mean_C is not None and t_prior_std_C is not None:
        params['T_pdf_type'] = 'normal'
        params['T_mean'] = t_prior_mean_C
        params['T_std'] = t_prior_std_C

    gs_lognormal = False
    if params.get('gs_pdf_type') in ['lognormal', 'uniform_log']:
        gs_lognormal = True
        if params.get('gs_pdf_type') == 'lognormal':
            params = prep_gs_lognormal(params, sweep_copy)
        gsref = sweep_copy['gs_params']['gsref']
        sweep_copy['gs'] = sweep_copy['gs'] / gsref
        params['gs'] = params['gs'] / gsref

    prior_statevars, _ = prior_model_probs(params, sweep_copy['state_names'])

    if gs_lognormal:
        gsref = sweep_copy['gs_params']['gsref']
        sweep_copy['gs'] = sweep_copy['gs'] * gsref
        params['gs'] = params['gs'] * gsref

    return prior_statevars, params


# ---------------------------------------------------------------------------
# Single-location worker  (called from Pool or sequentially)
# ---------------------------------------------------------------------------

def _process_one_location(args: Tuple) -> Optional[Dict[str, Any]]:
    """
    Process a single location for one anelastic method.

    Designed to be picklable for multiprocessing — takes a single
    tuple argument and returns a results dict (or None on error).

    When running in parallel, large arrays are read from module-level
    ``_shared`` (populated by ``_init_worker``).  The *args* tuple
    carries only small per-location scalars plus integer indices into
    the shared lists.

    When running sequentially (no Pool), the caller sets ``_shared``
    directly before the loop so the same code path is used.
    """
    (
        il,               # location index
        locname,
        lat, lon,
        z_min, z_max,
        use_vs, use_q,
        obs_vs, sigma_vs,
        obs_q, sigma_q,
        depth_key_idx,    # int index into _shared['precomputed_list']
        prior_idx,        # int index into _shared['prior_list']
        anelastic_method,
        save_ml_csv,
        has_depth_col,    # bool — whether to include 'z' in CSV record
        depth_val,        # actual depth value (or None)
        default_vs_error,
        default_q_error,
        melt_onset_depth_km,  # onset depth for piecewise selection (or None)
    ) = args

    # Look up shared arrays by index
    precomputed = _shared['precomputed_list'][depth_key_idx]
    sweep_vectors = _shared['sweep_vectors']
    prior_statevars = _shared['prior_list'][prior_idx]
    prior_no_melt = _shared['prior_no_melt_list'][prior_idx]

    # Select the appropriate prior based on depth
    if prior_no_melt is not None and melt_onset_depth_km is not None:
        loc_depth = depth_val if depth_val is not None else (z_min + z_max) / 2.0
        if loc_depth >= melt_onset_depth_km:
            prior_statevars = prior_no_melt

    try:
        # Honour the config-level obs_types flags (use_vs / use_q) so that
        # data presence alone does not override the user's intent.
        vs_exists = use_vs and obs_vs is not None and sigma_vs is not None
        q_exists = use_q and obs_q is not None and sigma_q is not None
        if not vs_exists and not q_exists:
            return None

        mean_vs = precomputed['meanVs'] if vs_exists else None
        mean_q = precomputed['meanQ'] if q_exists else None

        # --- likelihoods ---
        likelihood_vs = None
        likelihood_q = None
        if vs_exists:
            likelihood_vs = probability_distributions(
                'likelihood from residuals', obs_vs, sigma_vs, mean_vs
            )
        if q_exists:
            likelihood_q = probability_distributions(
                'likelihood from residuals', obs_q, sigma_q, mean_q
            )

        # --- posteriors ---
        if vs_exists:
            pS = probability_distributions('A|B', likelihood_vs, prior_statevars, 1.0)
        if q_exists:
            pS_q = probability_distributions('A|B', likelihood_q, prior_statevars, 1.0)
            if vs_exists:
                # Combined
                pS = probability_distributions(
                    'C|A,B conditionally independent',
                    likelihood_vs, likelihood_q, prior_statevars, 1.0,
                )
            else:
                pS = pS_q

        # Build a minimal "sweep" dict for extract_ml_estimates
        mini_sweep = dict(sweep_vectors)  # T, phi, gs, state_names, gs_params
        if mean_vs is not None:
            mini_sweep['meanVs'] = mean_vs
        if mean_q is not None:
            mini_sweep['meanQ'] = mean_q
        if 'meanEta' in precomputed:
            mini_sweep['meanEta'] = precomputed['meanEta']

        posterior = {
            'pS': pS,
            'state_names': sweep_vectors['state_names'],
        }
        for name in sweep_vectors['state_names']:
            posterior[name] = sweep_vectors[name]
        if vs_exists:
            posterior['obs_Vs'] = obs_vs
            posterior['sigma_Vs'] = sigma_vs
        if q_exists:
            posterior['obs_Q'] = obs_q
            posterior['sigma_Q'] = sigma_q

        ml_est = extract_ml_estimates(posterior, mini_sweep, anelastic_method)
        ml_est['lat'] = lat
        ml_est['lon'] = lon
        ml_est['z_min'] = z_min
        ml_est['z_max'] = z_max
        if vs_exists:
            ml_est['obs_Vs'] = obs_vs
            ml_est['sigma_Vs'] = sigma_vs
        if q_exists:
            ml_est['obs_Q'] = obs_q
            ml_est['sigma_Q'] = sigma_q

        # Build CSV record
        record = None
        if save_ml_csv:
            record = {
                'name': locname,
                'lat': lat,
                'lon': lon,
            }
            if has_depth_col and depth_val is not None:
                record['z'] = depth_val
            record['z_min'] = z_min
            record['z_max'] = z_max
            record['anelastic_method'] = anelastic_method
            record['T_ml'] = ml_est['T']['ml']
            record['T_std'] = ml_est['T']['std']
            record['T_mean'] = ml_est['T']['mean']
            record['phi_ml'] = ml_est['phi']['ml']
            record['phi_std'] = ml_est['phi']['std']
            record['phi_mean'] = ml_est['phi']['mean']
            record['gs_ml_mm'] = ml_est['gs']['ml_mm']
            record['gs_std_mm'] = ml_est['gs']['std_mm']
            record['gs_mean_mm'] = ml_est['gs']['mean_mm']
            if 'log10_eta' in ml_est:
                record['log10_eta_ml'] = ml_est['log10_eta']['ml']
                record['log10_eta_std'] = ml_est['log10_eta']['std']
                record['log10_eta_mean'] = ml_est['log10_eta']['mean']
            chi2_total = 0.0
            n_obs = 0
            if 'obs_Vs' in ml_est:
                record['Vs_obs'] = ml_est['obs_Vs']
                vs_pred = ml_est.get('predicted_Vs', np.nan)
                sig_vs = ml_est['sigma_Vs']
                record['Vs_pred'] = vs_pred
                record['Vs_misfit'] = (ml_est['obs_Vs'] - vs_pred) if not np.isnan(vs_pred) else np.nan
                if not np.isnan(vs_pred) and sig_vs > 0:
                    vs_chi2 = ((ml_est['obs_Vs'] - vs_pred) / sig_vs) ** 2
                    record['Vs_chi2'] = vs_chi2
                    chi2_total += vs_chi2
                    n_obs += 1
                else:
                    record['Vs_chi2'] = np.nan
            if 'obs_Q' in ml_est:
                record['Q_obs'] = ml_est['obs_Q']
                q_pred = ml_est.get('predicted_Q', np.nan)
                sig_q = ml_est['sigma_Q']
                record['Q_pred'] = q_pred
                record['Q_misfit'] = (ml_est['obs_Q'] - q_pred) if not np.isnan(q_pred) else np.nan
                if not np.isnan(q_pred) and sig_q > 0:
                    q_chi2 = ((ml_est['obs_Q'] - q_pred) / sig_q) ** 2
                    record['Q_chi2'] = q_chi2
                    chi2_total += q_chi2
                    n_obs += 1
                else:
                    record['Q_chi2'] = np.nan
            record['chi2_total'] = chi2_total if n_obs > 0 else np.nan

        # Return lightweight results if large-scale mode is active
        lightweight = _shared.get('lightweight_results', False)
        if lightweight:
            return {
                'il': il,
                'locname': locname,
                'ml_est': ml_est,
                'record': record,
            }

        # Marginal P(phi, T | S) for ensemble
        pS_norm = pS / np.sum(pS)
        p_joint = np.sum(pS_norm, axis=2)  # marginalise over grain size

        return {
            'il': il,
            'locname': locname,
            'ml_est': ml_est,
            'record': record,
            'p_joint': p_joint,
            'posterior_phi': posterior['phi'],
            'posterior_T': posterior['T'],
            'posterior': posterior,  # full dict for optional plot generation
        }

    except Exception as e:
        return None


def _process_one_location_indexed(indexed_args):
    """Wrapper that preserves index for imap_unordered ordering."""
    idx, args = indexed_args
    return idx, _process_one_location(args)


# ---------------------------------------------------------------------------
# Batch dispatcher
# ---------------------------------------------------------------------------

def run_locations_parallel(
    locations: List[Tuple[float, float]],
    names: List[str],
    z_ranges: List[Tuple[float, float]],
    seismic_model_data: Any,
    sweep: Dict[str, Any],
    anelastic_method: str,
    grain_size_prior,
    config,
    n_workers: int = 1,
    use_vs: bool = True,
    use_q: bool = True,
    melt_fraction_prior: Optional[MeltFractionPrior] = None,
    temperature_prior: Optional[TemperaturePrior] = None,
    lightweight_results: bool = False,
    on_batch_complete: Optional[Callable[[List[Optional[Dict[str, Any]]], Tuple[float, float]], None]] = None,
    skip_depth_keys: Optional[set] = None,
) -> List[Optional[Dict[str, Any]]]:
    """
    Process all locations for one anelastic method, optionally in parallel.

    Parameters
    ----------
    n_workers : int
        Number of worker processes (1 = sequential, >1 = multiprocessing).
    use_vs : bool
        Whether Vs observations should be used.
    use_q : bool
        Whether Q observations should be used.
    melt_fraction_prior : MeltFractionPrior, optional
        Melt fraction prior configuration.
    temperature_prior : TemperaturePrior, optional
        Temperature prior configuration.
    lightweight_results : bool
        If True, workers return only scalar ML estimates (no posterior arrays).
    on_batch_complete : callable, optional
        If provided, called after each depth batch with
        ``(batch_results, depth_key)``.  Results for that batch are then
        discarded to free memory.  The function returns an empty list.
    skip_depth_keys : set, optional
        Set of (z_min, z_max) tuples for depth batches to skip (already
        completed in a previous run).  Only used with depth-batched dispatch.
    """
    if not use_vs and not use_q:
        raise ValueError("At least one of use_vs or use_q must be True")

    n_locations = len(locations)
    use_preloaded = seismic_model_data is not None
    has_depth_col = (use_preloaded and seismic_model_data.depths is not None)

    # ------------------------------------------------------------------
    # 1. Pre-compute depth-averaged grids for each unique z-range
    # ------------------------------------------------------------------
    unique_z = {}
    for z_min, z_max in z_ranges:
        key = (z_min, z_max)
        if key not in unique_z:
            unique_z[key] = precompute_depth_averaged_sweep(
                sweep, anelastic_method, key,
            )

    # ------------------------------------------------------------------
    # 2. Pre-compute the prior(s)
    # ------------------------------------------------------------------
    melt_type = 'uniform'
    melt_onset_km = None
    prior_no_melt = None

    if melt_fraction_prior is not None:
        melt_type = melt_fraction_prior.phi_prior_type

    # Determine T prior parameters per unique depth
    use_geotherm_t_prior = (
        temperature_prior is not None
        and temperature_prior.t_prior_type == 'geotherm'
    )
    t_mean_by_depth = {}  # depth_key → T_mean_C (or None)
    t_std_C = None
    if use_geotherm_t_prior:
        from .vbr.thermal import load_geotherm
        t_std_C = temperature_prior.geotherm_std_C
        mid_depths = np.array([
            (z_min + z_max) / 2.0 for z_min, z_max in unique_z
        ])
        _, t_vals = load_geotherm(
            temperature_prior.geotherm_file, depth_km=mid_depths,
        )
        for (key, t_val) in zip(unique_z, t_vals):
            t_mean_by_depth[key] = float(t_val)

    def _build_prior(zero_melt=False, t_mean_C=None):
        return precompute_prior(
            sweep, grain_size_prior, zero_melt=zero_melt,
            t_prior_mean_C=t_mean_C,
            t_prior_std_C=t_std_C if t_mean_C is not None else None,
        )

    if use_geotherm_t_prior:
        # Per-depth priors (T mean varies by depth)
        prior_by_depth = {}       # depth_key → prior array
        prior_no_melt_by_depth = {}
        for depth_key in unique_z:
            t_mean = t_mean_by_depth[depth_key]
            if melt_type == 'zero_melt':
                prior_by_depth[depth_key], params = _build_prior(
                    zero_melt=True, t_mean_C=t_mean,
                )
            elif melt_type == 'piecewise_depth':
                prior_by_depth[depth_key], params = _build_prior(
                    zero_melt=False, t_mean_C=t_mean,
                )
                prior_no_melt_by_depth[depth_key], _ = _build_prior(
                    zero_melt=True, t_mean_C=t_mean,
                )
                melt_onset_km = melt_fraction_prior.onset_depth_km
            else:
                prior_by_depth[depth_key], params = _build_prior(
                    t_mean_C=t_mean,
                )
    else:
        # Single prior shared across all depths (original behavior)
        prior_by_depth = None
        if melt_type == 'zero_melt':
            prior_statevars, params = _build_prior(zero_melt=True)
        elif melt_type == 'piecewise_depth':
            prior_statevars, params = _build_prior(zero_melt=False)
            prior_no_melt, _ = _build_prior(zero_melt=True)
            melt_onset_km = melt_fraction_prior.onset_depth_km
        else:
            prior_statevars, params = _build_prior()

    sweep_vectors = {
        'T': sweep['T'].copy(),
        'phi': sweep['phi'].copy(),
        'gs': sweep['gs'].copy(),
        'state_names': list(sweep['state_names']),
        'gs_params': dict(sweep['gs_params']),
    }

    # ------------------------------------------------------------------
    # 3. Build shared data dict and lightweight per-location arg tuples
    # ------------------------------------------------------------------

    # Map each unique depth key to an integer index for compact pickling
    depth_keys_list = list(unique_z.keys())          # ordered list of (z_min, z_max)
    depth_key_to_idx = {k: i for i, k in enumerate(depth_keys_list)}
    precomputed_list = [unique_z[k] for k in depth_keys_list]

    # Build parallel lists of priors indexed the same way as depth keys
    prior_list = []       # prior_list[i] = prior array for depth_keys_list[i]
    prior_no_melt_list = []
    for depth_key in depth_keys_list:
        if prior_by_depth is not None:
            prior_list.append(prior_by_depth[depth_key])
            prior_no_melt_list.append(prior_no_melt_by_depth.get(depth_key))
        else:
            prior_list.append(prior_statevars)
            prior_no_melt_list.append(prior_no_melt)

    # Temperature-dependent melt prior: couple φ to T/T_solidus, using the
    # sweep solidus averaged over each depth range (built with a flat φ
    # prior above, so only the φ | T part changes)
    if melt_type == 'temperature_dependent':
        from .prior import solidus_in_depth_range, temperature_dependent_melt_prior
        from .vbr.params import C2K
        tsol = [solidus_in_depth_range(sweep, k) for k in depth_keys_list]
        prior_list = [
            temperature_dependent_melt_prior(
                p, sweep['T'], sweep['phi'], ts, melt_fraction_prior,
            )
            for p, ts in zip(prior_list, tsol)
        ]
        # Melt is allowed only above T_allow; say so, since an onset above
        # the sweep's T range silently means zero melt everywhere
        lo = melt_fraction_prior.tn_onset - melt_fraction_prior.tn_width
        t_allow = np.array(tsol) * lo - C2K
        print(f"     Melt prior (T-dependent): melt allowed above T/T_solidus = {lo:g} "
              f"-> {t_allow.min():.0f}-{t_allow.max():.0f} °C over these depths "
              f"(sweep T up to {np.max(sweep['T']):.0f} °C)")

    shared_data = {
        'precomputed_list': precomputed_list,
        'sweep_vectors': sweep_vectors,
        'prior_list': prior_list,
        'prior_no_melt_list': prior_no_melt_list,
        'lightweight_results': lightweight_results,
    }

    job_args = []
    for il, (lat, lon) in enumerate(locations):
        locname = names[il]
        z_min, z_max = z_ranges[il]
        depth_key = (z_min, z_max)
        dk_idx = depth_key_to_idx[depth_key]

        obs_vs = sigma_vs = obs_q = sigma_q = None
        depth_val = None

        if use_preloaded:
            if use_vs and seismic_model_data.Vs is not None:
                obs_vs = float(seismic_model_data.Vs[il])
                sigma_vs = (
                    float(seismic_model_data.Vs_error[il])
                    if seismic_model_data.Vs_error is not None
                    else config.default_vs_error
                )
            if use_q and seismic_model_data.Q is not None:
                obs_q = float(seismic_model_data.Q[il])
                sigma_q = (
                    float(seismic_model_data.Q_error[il])
                    if seismic_model_data.Q_error is not None
                    else config.default_q_error
                )
                # Apply percent mode if Q_error wasn't already converted during loading
                if seismic_model_data.Q_error is None and config.q_error_mode == 'percent':
                    sigma_q = obs_q * config.default_q_error / 100.0
            if has_depth_col:
                depth_val = seismic_model_data.depths[il]

        job_args.append((
            il, locname, lat, lon, z_min, z_max,
            use_vs, use_q,
            obs_vs, sigma_vs, obs_q, sigma_q,
            dk_idx, dk_idx,
            anelastic_method, config.save_ml_csv,
            has_depth_col, depth_val,
            config.default_vs_error, config.default_q_error,
            melt_onset_km,
        ))

    # ------------------------------------------------------------------
    # 4. Execute — sequential or parallel
    # ------------------------------------------------------------------
    if n_workers <= 1:
        # Sequential: populate _shared so _process_one_location can read it
        global _shared
        _shared = shared_data
        results = []
        for i, args in enumerate(job_args):
            if i % max(1, n_locations // 20) == 0 or i == n_locations - 1:
                print(f"     Processing location {i+1}/{n_locations}: {names[i]}")
            results.append(_process_one_location(args))
    else:
        import multiprocessing as mp
        import time as _time

        # Group jobs by depth key index for depth-batched dispatch
        depth_groups: Dict[int, List[Tuple[int, Tuple]]] = defaultdict(list)
        for global_idx, args in enumerate(job_args):
            dk_idx = args[12]  # depth_key_idx field
            depth_groups[dk_idx].append((global_idx, args))

        n_depths = len(depth_groups)
        use_depth_batching = on_batch_complete is not None

        if use_depth_batching:
            # ── Depth-batched dispatch (one Pool per depth layer) ──
            results: List[Optional[Dict[str, Any]]] = []
            n_done_total = 0
            t_start = _time.time()

            for batch_num, dk_idx in enumerate(sorted(depth_groups.keys())):
                depth_key = depth_keys_list[dk_idx]

                # Skip depths already completed in a previous run
                if skip_depth_keys and depth_key in skip_depth_keys:
                    group = depth_groups[dk_idx]
                    n_done_total += len(group)
                    print(
                        f"     Depth {batch_num+1}/{n_depths} "
                        f"({depth_key[0]:.0f}\u2013{depth_key[1]:.0f} km): "
                        f"SKIPPED (already completed)"
                    )
                    continue

                group = depth_groups[dk_idx]
                batch_size = len(group)

                # Build shared data with only this depth's arrays
                batch_shared = {
                    'precomputed_list': [precomputed_list[dk_idx]],
                    'sweep_vectors': sweep_vectors,
                    'prior_list': [prior_list[dk_idx]],
                    'prior_no_melt_list': [prior_no_melt_list[dk_idx]],
                    'lightweight_results': lightweight_results,
                }

                # Rewrite args to use index 0 (single-element lists)
                batch_args = []
                for _global_idx, orig_args in group:
                    rewritten = list(orig_args)
                    rewritten[12] = 0  # depth_key_idx → 0
                    rewritten[13] = 0  # prior_idx → 0
                    batch_args.append(tuple(rewritten))

                chunksize = max(1, batch_size // (n_workers * 4))
                batch_results = [None] * batch_size
                n_done_batch = 0
                report_interval = max(1, batch_size // 10)

                elapsed_total = _time.time() - t_start
                print(
                    f"     Depth {batch_num+1}/{n_depths} "
                    f"({depth_key[0]:.0f}–{depth_key[1]:.0f} km): "
                    f"{batch_size} locations "
                    f"[{n_done_total}/{n_locations} total, "
                    f"{elapsed_total:.0f}s elapsed]"
                )

                with mp.Pool(
                    processes=n_workers,
                    initializer=_init_worker,
                    initargs=(batch_shared,),
                ) as pool:
                    for res in pool.imap_unordered(
                        _process_one_location_indexed,
                        enumerate(batch_args),
                        chunksize=chunksize,
                    ):
                        idx, result = res
                        batch_results[idx] = result
                        n_done_batch += 1
                        n_done_total += 1
                        if n_done_batch % report_interval == 0 or n_done_batch == batch_size:
                            elapsed = _time.time() - t_start
                            rate = n_done_total / elapsed if elapsed > 0 else 0
                            eta = (n_locations - n_done_total) / rate if rate > 0 else 0
                            print(
                                f"       [{n_done_total}/{n_locations}] "
                                f"{100*n_done_total/n_locations:.0f}% done — "
                                f"{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining "
                                f"({rate:.1f} loc/s)"
                            )

                # Flush this batch via callback, then discard
                on_batch_complete(batch_results, depth_key)
                del batch_results

            n_ok = n_done_total  # approximate; callback handles counting
            print(f"     Completed {n_done_total}/{n_locations} locations "
                  f"across {n_depths} depth layers")

        else:
            # ── Single-pool dispatch (original behavior, small runs) ──
            print(f"     Dispatching {n_locations} locations across {n_workers} workers...")
            chunksize = max(1, n_locations // (n_workers * 4))
            results = [None] * n_locations
            n_done = 0
            report_interval = max(1, n_locations // 20)  # ~5% increments
            t_start = _time.time()

            with mp.Pool(
                processes=n_workers,
                initializer=_init_worker,
                initargs=(shared_data,),
            ) as pool:
                for res in pool.imap_unordered(
                    _process_one_location_indexed, enumerate(job_args), chunksize=chunksize
                ):
                    idx, result = res
                    results[idx] = result
                    n_done += 1
                    if n_done % report_interval == 0 or n_done == n_locations:
                        elapsed = _time.time() - t_start
                        rate = n_done / elapsed if elapsed > 0 else 0
                        eta = (n_locations - n_done) / rate if rate > 0 else 0
                        print(
                            f"     [{n_done}/{n_locations}] "
                            f"{100*n_done/n_locations:.0f}% done — "
                            f"{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining "
                            f"({rate:.1f} loc/s)"
                        )

            n_ok = sum(1 for r in results if r is not None)
            print(f"     Completed {n_ok}/{n_locations} locations successfully")

    return results
