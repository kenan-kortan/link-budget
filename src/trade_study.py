"""
Trade Study Module - Parameter Sweeps and Pareto Analysis

Implements parameter sweeps for frequency band, antenna size, FEC scheme,
and data rate. Generates Pareto frontiers for margin vs. mass/power/cost.

References:
- NASA Systems Engineering Handbook (SP-6105)
- CCSDS 401.0-B: Radio Frequency and Modulation Systems
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from itertools import product

from .link_budget import (
    LinkBudgetCalculator, LinkParameters, 
    FrequencyBand, ModulationType, create_link_params
)
from .modulation_fec import (
    FECCode, FEC_PERFORMANCE_TABLE, required_eb_n0_for_ber,
    adaptive_coding_modulation
)


@dataclass
class TradeOption:
    """Single trade study configuration option."""
    name: str
    frequency_band: FrequencyBand
    modulation: ModulationType
    fec_code: FECCode
    antenna_diameter_m: float
    tx_power_dbm: float
    data_rate_bps: float
    
    # Estimated metrics
    mass_kg: float = 0.0
    power_w: float = 0.0
    cost_factor: float = 1.0
    
    # Performance results (populated after analysis)
    link_margin_db: float = 0.0
    eb_n0_db: float = 0.0
    spectral_efficiency: float = 0.0


@dataclass
class TradeStudyResult:
    """Results from a complete trade study sweep."""
    options: List[TradeOption]
    baseline_option: str
    pareto_frontier: List[Dict]
    recommendations: List[str]
    summary_df: pd.DataFrame


def estimate_antenna_gain(diameter_m: float, freq_hz: float, efficiency: float = 0.55) -> float:
    """
    Estimate parabolic antenna gain.
    
    G = eta * (pi * D / lambda)^2
    
    Args:
        diameter_m: Antenna diameter (meters)
        freq_hz: Operating frequency (Hz)
        efficiency: Antenna efficiency (0-1)
        
    Returns:
        Antenna gain in dBi
    """
    c = 299792458.0
    wavelength = c / freq_hz
    gain_linear = efficiency * (np.pi * diameter_m / wavelength) ** 2
    gain_db = 10 * np.log10(gain_linear)
    return gain_db


def estimate_antenna_mass(diameter_m: float, freq_hz: float) -> float:
    """
    Rough antenna mass estimation based on diameter and frequency.
    
    Higher frequencies require more precise (heavier) structures.
    
    Args:
        diameter_m: Antenna diameter
        freq_hz: Operating frequency
        
    Returns:
        Estimated mass in kg
    """
    freq_ghz = freq_hz / 1e9
    
    # Base mass scales with area
    base_mass = 2.0 * (diameter_m ** 2)
    
    # Frequency factor (higher freq = heavier for precision)
    if freq_ghz < 5:
        freq_factor = 1.0
    elif freq_ghz < 15:
        freq_factor = 1.3
    else:
        freq_factor = 1.6
    
    return base_mass * freq_factor


def estimate_tx_power_consumption(pt_dbm: float, efficiency: float = 0.3) -> float:
    """
    Estimate transmitter power consumption.
    
    Args:
        pt_dbm: Output power (dBm)
        efficiency: PA efficiency (0-1)
        
    Returns:
        DC power consumption in Watts
    """
    pt_watts = 10 ** ((pt_dbm - 30) / 10.0)
    dc_watts = pt_watts / efficiency
    return dc_watts


def estimate_system_cost(
    diameter_m: float,
    freq_hz: float,
    tx_power_dbm: float,
    complexity_factor: float = 1.0
) -> float:
    """
    Relative cost estimation (not absolute dollars).
    
    Args:
        diameter_m: Antenna diameter
        freq_hz: Operating frequency
        tx_power_dbm: Transmit power
        complexity_factor: Additional complexity multiplier
        
    Returns:
        Relative cost factor (baseline = 1.0)
    """
    freq_ghz = freq_hz / 1e9
    
    # Cost factors
    antenna_cost = 1.0 + 0.5 * diameter_m
    rf_cost = 1.0 + 0.1 * (freq_ghz - 2)  # Higher freq = more expensive
    power_cost = 1.0 + 0.05 * (tx_power_dbm - 30)
    
    total_cost = antenna_cost * rf_cost * power_cost * complexity_factor
    return total_cost


def generate_trade_options(
    base_params: LinkParameters,
    frequency_bands: List[FrequencyBand] = None,
    modulations: List[ModulationType] = None,
    fec_codes: List[FECCode] = None,
    antenna_diameters: List[float] = None,
    tx_powers: List[float] = None,
    data_rates: List[float] = None
) -> List[TradeOption]:
    """
    Generate all combinations of trade study parameters.
    
    Args:
        base_params: Base link parameters
        frequency_bands: List of frequency bands to evaluate
        modulations: List of modulation types
        fec_codes: List of FEC codes
        antenna_diameters: List of antenna diameters (m)
        tx_powers: List of transmit powers (dBm)
        data_rates: List of data rates (bps)
        
    Returns:
        List of TradeOption objects
    """
    if frequency_bands is None:
        frequency_bands = [FrequencyBand.S, FrequencyBand.X, FrequencyBand.Ka]
    
    if modulations is None:
        modulations = [ModulationType.BPSK, ModulationType.QPSK, ModulationType.BPSK_8]
    
    if fec_codes is None:
        fec_codes = [FECCode.RS_255_223, FECCode.LDPC_RATE_1_2, FECCode.LDPC_RATE_3_4]
    
    if antenna_diameters is None:
        antenna_diameters = [0.3, 0.5, 1.0]
    
    if tx_powers is None:
        tx_powers = [27, 30, 33]
    
    if data_rates is None:
        data_rates = [0.5e6, 1e6, 2e6]
    
    options = []
    
    for freq, mod, fec, diam, pwr, rate in product(
        frequency_bands, modulations, fec_codes,
        antenna_diameters, tx_powers, data_rates
    ):
        # Skip invalid combinations
        if fec == FECCode.NONE and mod in [ModulationType.BPSK_8, ModulationType.QAM_16, ModulationType.QAM_64]:
            continue
        
        # Create option name
        name = f"{freq.name}_{mod.value}_{fec.value.split()[0]}_{diam}m_{pwr}dBm"
        
        # Estimate metrics
        mass = estimate_antenna_mass(diam, freq.value)
        power = estimate_tx_power_consumption(pwr)
        cost = estimate_system_cost(diam, freq.value, pwr)
        
        # Spectral efficiency
        bits_per_symbol = {
            ModulationType.BPSK: 1,
            ModulationType.QPSK: 2,
            ModulationType.BPSK_8: 3,
            ModulationType.QAM_16: 4,
            ModulationType.QAM_64: 6
        }.get(mod, 1)
        spec_eff = bits_per_symbol * fec.value.split('/')[-1] if '/' in fec.value else bits_per_symbol
        
        option = TradeOption(
            name=name,
            frequency_band=freq,
            modulation=mod,
            fec_code=fec,
            antenna_diameter_m=diam,
            tx_power_dbm=pwr,
            data_rate_bps=rate,
            mass_kg=mass,
            power_w=power,
            cost_factor=cost,
            spectral_efficiency=spec_eff
        )
        options.append(option)
    
    return options


def evaluate_trade_option(
    option: TradeOption,
    base_params: LinkParameters,
    range_km: float,
    elevation_deg: float,
    target_ber: float = 1e-5
) -> TradeOption:
    """
    Evaluate link performance for a trade option.
    
    Args:
        option: Trade option to evaluate
        base_params: Base link parameters
        range_km: Slant range (km)
        elevation_deg: Elevation angle (degrees)
        target_ber: Target bit error rate
        
    Returns:
        Updated TradeOption with performance metrics
    """
    # Calculate antenna gains
    gt_db = estimate_antenna_gain(option.antenna_diameter_m, option.frequency_band.value, efficiency=0.55)
    gr_db = 35.0  # Assume fixed ground station
    
    # Get required Eb/N0 for target BER
    required_eb_n0 = required_eb_n0_for_ber(
        target_ber, option.fec_code, option.modulation.value, margin_db=1.0
    )
    
    # Create link parameters
    params = create_link_params(
        pt_dbm=option.tx_power_dbm,
        freq_band=option.frequency_band,
        gt_db=gt_db,
        gr_db=gr_db,
        system_temp_k=base_params.system_temp_k,
        range_km=range_km,
        elevation_deg=elevation_deg,
        data_rate_bps=option.data_rate_bps,
        modulation=option.modulation,
        coding_rate=option.fec_code.value.split('/')[-1] if '/' in option.fec_code.value else 1.0
    )
    
    # Calculate link budget
    calc = LinkBudgetCalculator(params)
    budget = calc.compute_full_budget(required_eb_n0)
    
    # Store results
    option.link_margin_db = budget['performance']['link_margin_db']
    option.eb_n0_db = budget['receiver']['eb_n0_db']
    
    return option


def find_pareto_frontier(
    options: List[TradeOption],
    objectives: List[str] = ['link_margin_db', 'mass_kg'],
    maximize: List[bool] = [True, False]
) -> List[Dict]:
    """
    Find Pareto-optimal solutions from trade study results.
    
    Args:
        options: Evaluated trade options
        objectives: List of objective attribute names
        maximize: Which objectives to maximize (vs minimize)
        
    Returns:
        List of Pareto-optimal option dictionaries
    """
    pareto = []
    
    for i, opt_i in enumerate(options):
        is_dominated = False
        
        for j, opt_j in enumerate(options):
            if i == j:
                continue
            
            # Check if j dominates i
            dominates = True
            at_least_one_better = False
            
            for obj, max_flag in zip(objectives, maximize):
                val_i = getattr(opt_i, obj)
                val_j = getattr(opt_j, obj)
                
                if max_flag:
                    # Maximize this objective
                    if val_j < val_i:
                        dominates = False
                        break
                    elif val_j > val_i:
                        at_least_one_better = True
                else:
                    # Minimize this objective
                    if val_j > val_i:
                        dominates = False
                        break
                    elif val_j < val_i:
                        at_least_one_better = True
            
            if dominates and at_least_one_better:
                is_dominated = True
                break
        
        if not is_dominated:
            pareto.append({
                'name': opt_i.name,
                'link_margin_db': opt_i.link_margin_db,
                'mass_kg': opt_i.mass_kg,
                'power_w': opt_i.power_w,
                'cost_factor': opt_i.cost_factor,
                'spectral_efficiency': opt_i.spectral_efficiency,
                'frequency': opt_i.frequency_band.name,
                'modulation': opt_i.modulation.value,
                'fec': opt_i.fec_code.value
            })
    
    return pareto


def generate_recommendations(
    options: List[TradeOption],
    baseline_name: str,
    min_margin_db: float = 3.0,
    max_mass_kg: float = 10.0,
    max_power_w: float = 50.0
) -> List[str]:
    """
    Generate engineering recommendations from trade study.
    
    Args:
        options: Evaluated trade options
        baseline_name: Name of baseline configuration
        min_margin_db: Minimum acceptable link margin
        max_mass_kg: Maximum acceptable mass
        max_power_w: Maximum acceptable power
        
    Returns:
        List of recommendation strings
    """
    recommendations = []
    
    # Find baseline
    baseline = None
    for opt in options:
        if opt.name == baseline_name:
            baseline = opt
            break
    
    if baseline is None:
        recommendations.append("Warning: Baseline configuration not found")
        return recommendations
    
    # Filter feasible options
    feasible = [
        opt for opt in options
        if opt.link_margin_db >= min_margin_db
        and opt.mass_kg <= max_mass_kg
        and opt.power_w <= max_power_w
    ]
    
    if not feasible:
        recommendations.append(
            f"No configurations meet all constraints "
            f"(margin >= {min_margin_db} dB, mass <= {max_mass_kg} kg, power <= {max_power_w} W)"
        )
        return recommendations
    
    # Find best by different criteria
    best_margin = max(feasible, key=lambda x: x.link_margin_db)
    best_mass = min(feasible, key=lambda x: x.mass_kg)
    best_power = min(feasible, key=lambda x: x.power_w)
    best_spec_eff = max(feasible, key=lambda x: x.spectral_efficiency)
    
    # Generate recommendations
    recommendations.append(
        f"Highest margin: {best_margin.name} ({best_margin.link_margin_db:.1f} dB)"
    )
    recommendations.append(
        f"Lowest mass: {best_mass.name} ({best_mass.mass_kg:.1f} kg)"
    )
    recommendations.append(
        f"Lowest power: {best_power.name} ({best_power.power_w:.1f} W)"
    )
    recommendations.append(
        f"Highest spectral efficiency: {best_spec_eff.name} "
        f"({best_spec_eff.spectral_efficiency:.2f} bps/Hz)"
    )
    
    # Compare to baseline
    if baseline.link_margin_db >= min_margin_db:
        improvements = [
            opt for opt in feasible
            if opt.link_margin_db > baseline.link_margin_db + 1.0
            and opt.mass_kg <= baseline.mass_kg * 1.2
        ]
        if improvements:
            best_improvement = max(improvements, key=lambda x: x.link_margin_db)
            delta = best_improvement.link_margin_db - baseline.link_margin_db
            recommendations.append(
                f"Recommended upgrade: {best_improvement.name} "
                f"(+{delta:.1f} dB margin vs baseline)"
            )
    
    # Frequency band observations
    for band in [FrequencyBand.S, FrequencyBand.X, FrequencyBand.Ka]:
        band_opts = [opt for opt in feasible if opt.frequency_band == band]
        if band_opts:
            avg_margin = np.mean([o.link_margin_db for o in band_opts])
            recommendations.append(
                f"{band.name}-band average margin: {avg_margin:.1f} dB"
            )
    
    return recommendations


def run_trade_study(
    base_params: LinkParameters,
    range_km: float = 1000.0,
    elevation_deg: float = 45.0,
    baseline_config: Dict = None,
    constraints: Dict = None
) -> TradeStudyResult:
    """
    Run complete trade study with default parameter sweeps.
    
    Args:
        base_params: Base link parameters
        range_km: Slant range for evaluation
        elevation_deg: Elevation angle for evaluation
        baseline_config: Baseline configuration dict
        constraints: Constraint dictionary
        
    Returns:
        TradeStudyResult with full analysis
    """
    if constraints is None:
        constraints = {
            'min_margin_db': 3.0,
            'max_mass_kg': 10.0,
            'max_power_w': 50.0
        }
    
    # Generate options
    options = generate_trade_options(base_params)
    
    # Evaluate all options
    evaluated_options = []
    for opt in options:
        evaluated = evaluate_trade_option(
            opt, base_params, range_km, elevation_deg
        )
        evaluated_options.append(evaluated)
    
    # Determine baseline
    if baseline_config is None:
        baseline_name = "S_BPSK_RS_0.5m_30dBm"
    else:
        baseline_name = baseline_config.get('name', 'baseline')
    
    # Find Pareto frontier
    pareto = find_pareto_frontier(
        evaluated_options,
        objectives=['link_margin_db', 'mass_kg', 'power_w'],
        maximize=[True, False, False]
    )
    
    # Generate recommendations
    recommendations = generate_recommendations(
        evaluated_options,
        baseline_name,
        constraints['min_margin_db'],
        constraints['max_mass_kg'],
        constraints['max_power_w']
    )
    
    # Create summary DataFrame
    summary_data = []
    for opt in evaluated_options:
        summary_data.append({
            'name': opt.name,
            'frequency': opt.frequency_band.name,
            'modulation': opt.modulation.value,
            'fec': opt.fec_code.value,
            'antenna_diameter_m': opt.antenna_diameter_m,
            'tx_power_dbm': opt.tx_power_dbm,
            'data_rate_bps': opt.data_rate_bps,
            'link_margin_db': opt.link_margin_db,
            'eb_n0_db': opt.eb_n0_db,
            'mass_kg': opt.mass_kg,
            'power_w': opt.power_w,
            'cost_factor': opt.cost_factor,
            'spectral_efficiency': opt.spectral_efficiency
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    return TradeStudyResult(
        options=evaluated_options,
        baseline_option=baseline_name,
        pareto_frontier=pareto,
        recommendations=recommendations,
        summary_df=summary_df
    )
