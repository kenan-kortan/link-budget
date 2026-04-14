"""
Modulation & FEC Library - BER Curves and Coding Gains

Implements BER vs. Eb/N0 curves for various modulation schemes and
coding gains per CCSDS 401.0-B standards.

References:
- CCSDS 401.0-B: Radio Frequency and Modulation Systems
- Proakis, Digital Communications
- ITU-R S.1721: Interference analysis for satellite links
"""

import numpy as np
from scipy.special import erfc, erfcinv
from dataclasses import dataclass
from typing import Dict, List, Tuple
from enum import Enum


class FECCode(Enum):
    """Forward Error Correction codes per CCSDS standards."""
    NONE = "Uncoded"
    RS_255_223 = "Reed-Solomon (255,223)"      # Classic CCSDS
    LDPC_RATE_1_2 = "LDPC Rate 1/2"             # Modern CCSDS
    LDPC_RATE_2_3 = "LDPC Rate 2/3"
    LDPC_RATE_3_4 = "LDPC Rate 3/4"
    LDPC_RATE_5_6 = "LDPC Rate 5/6"
    TURBO_RATE_1_2 = "Turbo Rate 1/2"
    TURBO_RATE_1_3 = "Turbo Rate 1/3"
    TURBO_RATE_1_4 = "Turbo Rate 1/4"
    TURBO_RATE_1_6 = "Turbo Rate 1/6"


@dataclass
class FECPerformance:
    """FEC code performance characteristics."""
    code: FECCode
    coding_rate: float
    nominal_coding_gain_db: float
    asymptotic_gain_db: float
    ber_floor: float
    min_eb_n0_for_ber_1e5: float  # Required Eb/N0 for BER=1e-5


# CCSDS 401.0-B reference performance data
# Values are approximate based on standard specifications
FEC_PERFORMANCE_TABLE = {
    FECCode.NONE: FECPerformance(
        code=FECCode.NONE,
        coding_rate=1.0,
        nominal_coding_gain_db=0.0,
        asymptotic_gain_db=0.0,
        ber_floor=0.0,
        min_eb_n0_for_ber_1e5=9.6  # BPSK theoretical
    ),
    FECCode.RS_255_223: FECPerformance(
        code=FECCode.RS_255_223,
        coding_rate=223/255,
        nominal_coding_gain_db=5.8,
        asymptotic_gain_db=7.0,
        ber_floor=1e-11,
        min_eb_n0_for_ber_1e5=5.8
    ),
    FECCode.LDPC_RATE_1_2: FECPerformance(
        code=FECCode.LDPC_RATE_1_2,
        coding_rate=0.5,
        nominal_coding_gain_db=8.5,
        asymptotic_gain_db=10.5,
        ber_floor=1e-15,
        min_eb_n0_for_ber_1e5=1.0
    ),
    FECCode.LDPC_RATE_2_3: FECPerformance(
        code=FECCode.LDPC_RATE_2_3,
        coding_rate=2/3,
        nominal_coding_gain_db=7.5,
        asymptotic_gain_db=9.0,
        ber_floor=1e-15,
        min_eb_n0_for_ber_1e5=2.0
    ),
    FECCode.LDPC_RATE_3_4: FECPerformance(
        code=FECCode.LDPC_RATE_3_4,
        coding_rate=3/4,
        nominal_coding_gain_db=6.8,
        asymptotic_gain_db=8.2,
        ber_floor=1e-15,
        min_eb_n0_for_ber_1e5=2.8
    ),
    FECCode.LDPC_RATE_5_6: FECPerformance(
        code=FECCode.LDPC_RATE_5_6,
        coding_rate=5/6,
        nominal_coding_gain_db=6.0,
        asymptotic_gain_db=7.5,
        ber_floor=1e-15,
        min_eb_n0_for_ber_1e5=3.5
    ),
    FECCode.TURBO_RATE_1_2: FECPerformance(
        code=FECCode.TURBO_RATE_1_2,
        coding_rate=0.5,
        nominal_coding_gain_db=9.0,
        asymptotic_gain_db=11.0,
        ber_floor=1e-6,
        min_eb_n0_for_ber_1e5=0.5
    ),
    FECCode.TURBO_RATE_1_3: FECPerformance(
        code=FECCode.TURBO_RATE_1_3,
        coding_rate=1/3,
        nominal_coding_gain_db=10.0,
        asymptotic_gain_db=12.0,
        ber_floor=1e-6,
        min_eb_n0_for_ber_1e5=-0.5
    ),
    FECCode.TURBO_RATE_1_4: FECPerformance(
        code=FECCode.TURBO_RATE_1_4,
        coding_rate=0.25,
        nominal_coding_gain_db=10.5,
        asymptotic_gain_db=12.5,
        ber_floor=1e-6,
        min_eb_n0_for_ber_1e5=-1.0
    ),
    FECCode.TURBO_RATE_1_6: FECPerformance(
        code=FECCode.TURBO_RATE_1_6,
        coding_rate=1/6,
        nominal_coding_gain_db=11.0,
        asymptotic_gain_db=13.0,
        ber_floor=1e-6,
        min_eb_n0_for_ber_1e5=-1.5
    )
}


def ber_bpsk_theoretical(eb_n0_db: float) -> float:
    """
    Calculate theoretical BER for BPSK in AWGN.
    
    BER = 0.5 * erfc(sqrt(Eb/N0))
    
    Args:
        eb_n0_db: Eb/N0 in dB
        
    Returns:
        Bit Error Rate
    """
    eb_n0_linear = 10 ** (eb_n0_db / 10.0)
    ber = 0.5 * erfc(np.sqrt(eb_n0_linear))
    return ber


def ber_qpsk_theoretical(eb_n0_db: float) -> float:
    """
    Calculate theoretical BER for QPSK in AWGN.
    
    QPSK has same BER as BPSK when expressed in terms of Eb/N0.
    
    Args:
        eb_n0_db: Eb/N0 in dB
        
    Returns:
        Bit Error Rate
    """
    return ber_bpsk_theoretical(eb_n0_db)


def ber_8psk_theoretical(eb_n0_db: float) -> float:
    """
    Calculate approximate theoretical BER for 8PSK in AWGN.
    
    Uses union bound approximation.
    
    Args:
        eb_n0_db: Eb/N0 in dB
        
    Returns:
        Bit Error Rate
    """
    eb_n0_linear = 10 ** (eb_n0_db / 10.0)
    # Approximate BER for 8PSK with Gray coding
    ber = (2.0 / 3.0) * erfc(np.sqrt(3 * eb_n0_linear * np.sin(np.pi/8)**2))
    return ber


def ber_16qam_theoretical(eb_n0_db: float) -> float:
    """
    Calculate theoretical BER for 16QAM in AWGN.
    
    Args:
        eb_n0_db: Eb/N0 in dB
        
    Returns:
        Bit Error Rate
    """
    eb_n0_linear = 10 ** (eb_n0_db / 10.0)
    # BER for square 16QAM with Gray coding
    ber = (3.0 / 8.0) * erfc(np.sqrt(0.1 * eb_n0_linear))
    return ber


def ber_64qam_theoretical(eb_n0_db: float) -> float:
    """
    Calculate theoretical BER for 64QAM in AWGN.
    
    Args:
        eb_n0_db: Eb/N0 in dB
        
    Returns:
        Bit Error Rate
    """
    eb_n0_linear = 10 ** (eb_n0_db / 10.0)
    # BER for square 64QAM with Gray coding
    ber = (7.0 / 24.0) * erfc(np.sqrt(1.0 / 42.0 * eb_n0_linear))
    return ber


def ber_with_coding(
    eb_n0_db: float,
    fec_code: FECCode,
    modulation: str = "BPSK"
) -> float:
    """
    Estimate BER with forward error correction.
    
    Uses piecewise approximation based on coding gain curves.
    
    Args:
        eb_n0_db: Uncoded Eb/N0 in dB
        fec_code: FEC code enumeration
        modulation: Modulation type string
        
    Returns:
        Coded BER
    """
    if fec_code == FECCode.NONE:
        # Return uncoded BER based on modulation
        if modulation.upper() == "BPSK" or modulation.upper() == "QPSK":
            return ber_bpsk_theoretical(eb_n0_db)
        elif modulation.upper() == "8PSK":
            return ber_8psk_theoretical(eb_n0_db)
        elif modulation.upper() == "16QAM":
            return ber_16qam_theoretical(eb_n0_db)
        elif modulation.upper() == "64QAM":
            return ber_64qam_theoretical(eb_n0_db)
        else:
            return ber_bpsk_theoretical(eb_n0_db)
    
    # Get FEC performance parameters
    perf = FEC_PERFORMANCE_TABLE[fec_code]
    
    # Effective Eb/N0 after accounting for coding rate
    eb_n0_effective = eb_n0_db + 10 * np.log10(perf.coding_rate)
    
    # Apply coding gain model
    # This is a simplified model - actual performance depends on code specifics
    if eb_n0_effective < perf.min_eb_n0_for_ber_1e5 - 2:
        # Below threshold - very poor performance
        ber = 0.5
    elif eb_n0_effective < perf.min_eb_n0_for_ber_1e5:
        # Transition region - exponential decay
        delta = eb_n0_effective - (perf.min_eb_n0_for_ber_1e5 - 2)
        ber = 0.5 * np.exp(-5 * delta)
    else:
        # Above threshold - use coding gain approximation
        eb_n0_coded = eb_n0_effective + perf.nominal_coding_gain_db
        ber_uncoded = ber_bpsk_theoretical(eb_n0_coded)
        ber = max(ber_uncoded, perf.ber_floor)
    
    return ber


def required_eb_n0_for_ber(
    target_ber: float,
    fec_code: FECCode,
    modulation: str = "BPSK",
    margin_db: float = 1.0
) -> float:
    """
    Calculate required Eb/N0 to achieve target BER.
    
    Uses binary search to find required Eb/N0.
    
    Args:
        target_ber: Target bit error rate
        fec_code: FEC code enumeration
        modulation: Modulation type string
        margin_db: Additional implementation margin (dB)
        
    Returns:
        Required Eb/N0 in dB
    """
    # Binary search for required Eb/N0
    eb_n0_min, eb_n0_max = -5.0, 20.0
    
    for _ in range(50):  # Sufficient iterations for convergence
        eb_n0_mid = (eb_n0_min + eb_n0_max) / 2
        ber_mid = ber_with_coding(eb_n0_mid, fec_code, modulation)
        
        if ber_mid > target_ber:
            eb_n0_min = eb_n0_mid
        else:
            eb_n0_max = eb_n0_mid
    
    return eb_n0_mid + margin_db


def generate_ber_curves(
    eb_n0_range_db: np.ndarray,
    fec_codes: List[FECCode] = None,
    modulation: str = "BPSK"
) -> Dict[str, np.ndarray]:
    """
    Generate BER curves for multiple FEC schemes.
    
    Args:
        eb_n0_range_db: Array of Eb/N0 values (dB)
        fec_codes: List of FEC codes to plot (default: all)
        modulation: Modulation type
        
    Returns:
        Dictionary mapping code names to BER arrays
    """
    if fec_codes is None:
        fec_codes = list(FEC_PERFORMANCE_TABLE.keys())
    
    curves = {}
    for code in fec_codes:
        ber_array = np.array([
            ber_with_coding(eb_n0, code, modulation) 
            for eb_n0 in eb_n0_range_db
        ])
        curves[code.value] = ber_array
    
    return curves


def adaptive_coding_modulation(
    available_eb_n0_db: float,
    target_ber: float = 1e-5,
    margin_db: float = 2.0
) -> Tuple[FECCode, str, float]:
    """
    Recommend optimal ACM scheme for given channel conditions.
    
    Selects highest spectral efficiency modulation/coding combination
    that meets BER target with specified margin.
    
    Args:
        available_eb_n0_db: Available Eb/N0 from link budget (dB)
        target_ber: Target bit error rate
        margin_db: Required link margin (dB)
        
    Returns:
        Tuple of (recommended FEC, modulation, achieved margin)
    """
    # Spectral efficiency ranking (bits/s/Hz)
    acm_schemes = [
        ("64QAM", 6.0),
        ("16QAM", 4.0),
        ("8PSK", 3.0),
        ("QPSK", 2.0),
        ("BPSK", 1.0)
    ]
    
    # Try each scheme with different coding rates
    best_scheme = None
    best_efficiency = 0
    best_margin = -np.inf
    
    effective_eb_n0 = available_eb_n0_db - margin_db
    
    for mod_name, bits_per_symbol in acm_schemes:
        for fec_code, perf in FEC_PERFORMANCE_TABLE.items():
            if fec_code == FECCode.NONE and mod_name in ["16QAM", "64QAM"]:
                continue  # Skip high-order QAM without coding
            
            # Check if this combination works
            required = required_eb_n0_for_ber(
                target_ber, fec_code, mod_name, margin_db=0
            )
            
            if effective_eb_n0 >= required:
                spectral_eff = bits_per_symbol * perf.coding_rate
                achieved_margin = effective_eb_n0 - required
                
                if spectral_eff > best_efficiency or (
                    spectral_eff == best_efficiency and achieved_margin > best_margin
                ):
                    best_efficiency = spectral_eff
                    best_margin = achieved_margin
                    best_scheme = (fec_code, mod_name)
    
    if best_scheme is None:
        # Fall back to most robust scheme
        return FECCode.TURBO_RATE_1_6, "BPSK", available_eb_n0_db - required_eb_n0_for_ber(
            target_ber, FECCode.TURBO_RATE_1_6, "BPSK", margin_db=0
        )
    
    return best_scheme[0], best_scheme[1], best_margin


def get_coding_gain_table() -> dict:
    """
    Return summary table of FEC coding gains.
    
    Returns:
        Dictionary with coding gain information for all schemes
    """
    table = {}
    for code, perf in FEC_PERFORMANCE_TABLE.items():
        table[code.value] = {
            'coding_rate': perf.coding_rate,
            'nominal_gain_db': perf.nominal_coding_gain_db,
            'asymptotic_gain_db': perf.asymptotic_gain_db,
            'eb_n0_for_ber_1e5': perf.min_eb_n0_for_ber_1e5,
            'ber_floor': perf.ber_floor
        }
    return table
