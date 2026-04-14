"""
Link Budget Engine - Core RF Calculations

Implements Friis transmission equation, noise temperature calculations,
atmospheric losses (ITU-R P.676/P.618), and link margin analysis.

References:
- ITU-R P.676: Attenuation by atmospheric gases
- ITU-R P.618: Propagation data required for Earth-space links
- CCSDS 401.0-B: Radio Frequency and Modulation Systems
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from enum import Enum


class FrequencyBand(Enum):
    """Standard satellite communication frequency bands."""
    L = 1.5e9      # 1-2 GHz
    S = 2.5e9      # 2-4 GHz
    C = 5.0e9      # 4-8 GHz
    X = 10.0e9     # 8-12 GHz
    Ku = 15.0e9    # 12-18 GHz
    K = 20.0e9     # 18-27 GHz
    Ka = 30.0e9    # 27-40 GHz


class ModulationType(Enum):
    """Supported modulation schemes."""
    BPSK = "BPSK"
    QPSK = "QPSK"
    BPSK_8 = "8PSK"
    QAM_16 = "16QAM"
    QAM_64 = "64QAM"


@dataclass
class LinkParameters:
    """Container for link budget input parameters."""
    
    # Transmitter parameters
    pt_dbm: float           # Transmit power (dBm)
    freq_hz: float          # Carrier frequency (Hz)
    gt_db: float            # Transmit antenna gain (dBi)
    
    # Receiver parameters
    gr_db: float            # Receive antenna gain (dBi)
    system_temp_k: float    # System noise temperature (K)
    
    # Link geometry
    range_km: float         # Slant range (km)
    elevation_deg: float    # Elevation angle (degrees)
    
    # Signal parameters
    data_rate_bps: float    # Data rate (bps)
    modulation: ModulationType
    coding_rate: float      # FEC coding rate (e.g., 0.5, 0.75)
    
    # Losses
    pointing_loss_db: float = 0.5       # Pointing loss (dB)
    polarization_loss_db: float = 0.3   # Polarization mismatch (dB)
    implementation_loss_db: float = 1.0 # Implementation loss (dB)
    
    # Environment
    rain_zone: str = "ITUR_P Zone 1"    # Rain zone for ITU-R P.618
    outage_percent: float = 0.01        # Outage percentage (%)


class LinkBudgetCalculator:
    """
    Core link budget calculator implementing CCSDS/ITU-R standards.
    """
    
    # Physical constants
    C = 299792458.0       # Speed of light (m/s)
    K_BOLTZMANN = 1.380649e-23  # Boltzmann constant (J/K)
    
    def __init__(self, params: LinkParameters):
        self.params = params
    
    def wavelength(self) -> float:
        """Calculate wavelength in meters."""
        return self.C / self.params.freq_hz
    
    def free_space_path_loss(self) -> float:
        """
        Calculate Free Space Path Loss (FSPL) in dB.
        
        FSPL = 20*log10(4*pi*R/lambda)
        
        Returns:
            FSPL in dB
        """
        range_m = self.params.range_km * 1000.0
        wavelength = self.wavelength()
        fspl_db = 20 * np.log10(4 * np.pi * range_m / wavelength)
        return fspl_db
    
    def atmospheric_gas_loss(self) -> float:
        """
        Estimate atmospheric gas attenuation using ITU-R P.676 simplified model.
        
        Approximate values for zenith attenuation at sea level:
        - S-band: ~0.01 dB
        - X-band: ~0.03 dB
        - Ka-band: ~0.1-0.3 dB (oxygen absorption)
        
        Returns:
            Atmospheric gas loss in dB
        """
        freq_ghz = self.params.freq_hz / 1e9
        elevation_rad = np.radians(self.params.elevation_deg)
        
        # Simplified model: zenith attenuation scaled by elevation
        # More accurate models would use full ITU-R P.676 profiles
        if freq_ghz < 10:
            zenith_attenuation = 0.02 * (freq_ghz / 10) ** 2
        elif freq_ghz < 30:
            zenith_attenuation = 0.02 + 0.05 * ((freq_ghz - 10) / 20)
        else:
            zenith_attenuation = 0.07 + 0.1 * ((freq_ghz - 30) / 10)
        
        # Scale by elevation (slant path through atmosphere)
        if elevation_rad > 0:
            slant_factor = 1.0 / np.sin(elevation_rad)
        else:
            slant_factor = 10.0  # Horizon limit
        
        atmospheric_loss = min(zenith_attenuation * slant_factor, 30.0)  # Cap at 30 dB
        return atmospheric_loss
    
    def rain_attenuation(self, outage_percent: Optional[float] = None) -> float:
        """
        Estimate rain attenuation using ITU-R P.618 simplified model.
        
        This is a simplified approximation. Full implementation would require:
        - Rain rate statistics for specific location
        - Effective path length calculation
        - Frequency-dependent coefficients
        
        Args:
            outage_percent: Override default outage percentage
            
        Returns:
            Rain attenuation in dB
        """
        if outage_percent is None:
            outage_percent = self.params.outage_percent
        
        freq_ghz = self.params.freq_hz / 1e9
        elevation_rad = np.radians(self.params.elevation_deg)
        
        # Simplified rain model - typical values for moderate rain zone
        # Actual implementation should use ITU-R P.837 rain maps
        if freq_ghz < 10:
            # S/X band: minimal rain impact
            rain_atten_zenith = 0.1 * (outage_percent / 0.01) ** 0.3
        elif freq_ghz < 20:
            # Ku band: moderate rain impact
            rain_atten_zenith = 0.5 * (outage_percent / 0.01) ** 0.3
        else:
            # Ka band: significant rain impact
            rain_atten_zenith = 2.0 * (outage_percent / 0.01) ** 0.3
        
        # Scale by elevation
        if elevation_rad > 0:
            slant_factor = 1.0 / np.sin(elevation_rad)
        else:
            slant_factor = 10.0
        
        rain_attenuation = min(rain_atten_zenith * slant_factor, 50.0)
        return rain_attenuation
    
    def total_losses(self) -> dict:
        """
        Calculate all link losses.
        
        Returns:
            Dictionary of individual losses and total loss (all in dB)
        """
        fspl = self.free_space_path_loss()
        atmospheric = self.atmospheric_gas_loss()
        rain = self.rain_attenuation()
        
        losses = {
            'free_space_path_loss_db': fspl,
            'atmospheric_gas_loss_db': atmospheric,
            'rain_attenuation_db': rain,
            'pointing_loss_db': self.params.pointing_loss_db,
            'polarization_loss_db': self.params.polarization_loss_db,
            'implementation_loss_db': self.params.implementation_loss_db,
            'total_loss_db': (fspl + atmospheric + rain + 
                             self.params.pointing_loss_db + 
                             self.params.polarization_loss_db + 
                             self.params.implementation_loss_db)
        }
        return losses
    
    def received_power(self) -> float:
        """
        Calculate received power using Friis transmission equation.
        
        Pr = Pt + Gt + Gr - L_total
        
        Returns:
            Received power in dBm
        """
        losses = self.total_losses()
        pr_dbm = (self.params.pt_dbm + self.params.gt_db + 
                  self.params.gr_db - losses['total_loss_db'])
        return pr_dbm
    
    def noise_power(self, bandwidth_hz: Optional[float] = None) -> float:
        """
        Calculate thermal noise power.
        
        N = kTB (in watts) or N_dBm = 10*log10(k*T*B*1000)
        
        Args:
            bandwidth_hz: Noise bandwidth (defaults to symbol rate)
            
        Returns:
            Noise power in dBm
        """
        if bandwidth_hz is None:
            # Approximate bandwidth from data rate and modulation
            bits_per_symbol = self._bits_per_symbol()
            symbol_rate = self.params.data_rate_bps / bits_per_symbol
            bandwidth_hz = symbol_rate * 1.2  # Roll-off factor
        
        noise_watts = self.K_BOLTZMANN * self.params.system_temp_k * bandwidth_hz
        noise_dbm = 10 * np.log10(noise_watts * 1000)
        return noise_dbm
    
    def _bits_per_symbol(self) -> float:
        """Get bits per symbol for modulation type."""
        mapping = {
            ModulationType.BPSK: 1.0,
            ModulationType.QPSK: 2.0,
            ModulationType.BPSK_8: 3.0,
            ModulationType.QAM_16: 4.0,
            ModulationType.QAM_64: 6.0
        }
        return mapping.get(self.params.modulation, 1.0)
    
    def carrier_to_noise_ratio(self) -> float:
        """
        Calculate Carrier-to-Noise ratio (C/N).
        
        Returns:
            C/N in dB-Hz
        """
        pr_dbm = self.received_power()
        noise_spectral_density = (10 * np.log10(self.K_BOLTZMANN) + 
                                  10 * np.log10(self.params.system_temp_k) + 
                                  30)  # Convert to dBm/Hz
        cn0_dbhz = pr_dbm - noise_spectral_density
        return cn0_dbhz
    
    def eb_n0(self) -> float:
        """
        Calculate Energy-per-bit to Noise-density ratio (Eb/N0).
        
        Eb/N0 = C/N0 - 10*log10(Rb)
        
        Returns:
            Eb/N0 in dB
        """
        cn0 = self.carrier_to_noise_ratio()
        eb_n0_db = cn0 - 10 * np.log10(self.params.data_rate_bps)
        return eb_n0_db
    
    def gt_system(self) -> float:
        """
        Calculate receiver figure of merit (G/T).
        
        G/T = Gr - 10*log10(Tsys)
        
        Returns:
            G/T in dB/K
        """
        gt_dbk = self.params.gr_db - 10 * np.log10(self.params.system_temp_k)
        return gt_dbk
    
    def link_margin(self, required_eb_n0: float) -> float:
        """
        Calculate link margin.
        
        Margin = Eb/N0_actual - Eb/N0_required
        
        Args:
            required_eb_n0: Required Eb/N0 for target BER (dB)
            
        Returns:
            Link margin in dB
        """
        actual_eb_n0 = self.eb_n0()
        margin = actual_eb_n0 - required_eb_n0
        return margin
    
    def compute_full_budget(self, required_eb_n0: float) -> dict:
        """
        Compute complete link budget summary.
        
        Args:
            required_eb_n0: Required Eb/N0 for target performance (dB)
            
        Returns:
            Complete link budget dictionary
        """
        losses = self.total_losses()
        
        budget = {
            'transmitter': {
                'power_dbm': self.params.pt_dbm,
                'antenna_gain_db': self.params.gt_db,
                'eirp_dbm': self.params.pt_dbm + self.params.gt_db
            },
            'path_losses': losses,
            'receiver': {
                'antenna_gain_db': self.params.gr_db,
                'system_temp_k': self.params.system_temp_k,
                'gt_dbk': self.gt_system(),
                'received_power_dbm': self.received_power(),
                'noise_power_dbm': self.noise_power(),
                'cn0_dbhz': self.carrier_to_noise_ratio(),
                'eb_n0_db': self.eb_n0()
            },
            'performance': {
                'required_eb_n0_db': required_eb_n0,
                'link_margin_db': self.link_margin(required_eb_n0),
                'data_rate_bps': self.params.data_rate_bps,
                'modulation': self.params.modulation.value,
                'coding_rate': self.params.coding_rate
            },
            'geometry': {
                'frequency_hz': self.params.freq_hz,
                'wavelength_m': self.wavelength(),
                'range_km': self.params.range_km,
                'elevation_deg': self.params.elevation_deg
            }
        }
        
        return budget


def create_link_params(
    pt_dbm: float = 30.0,
    freq_band: FrequencyBand = FrequencyBand.S,
    gt_db: float = 2.0,
    gr_db: float = 35.0,
    system_temp_k: float = 500.0,
    range_km: float = 1000.0,
    elevation_deg: float = 45.0,
    data_rate_bps: float = 1e6,
    modulation: ModulationType = ModulationType.QPSK,
    coding_rate: float = 0.5,
    **kwargs
) -> LinkParameters:
    """
    Factory function to create LinkParameters with sensible defaults.
    
    Args:
        pt_dbm: Transmit power (dBm)
        freq_band: Frequency band enumeration
        gt_db: Transmit antenna gain (dBi)
        gr_db: Receive antenna gain (dBi)
        system_temp_k: System noise temperature (K)
        range_km: Slant range (km)
        elevation_deg: Elevation angle (degrees)
        data_rate_bps: Data rate (bps)
        modulation: Modulation type
        coding_rate: FEC coding rate
        **kwargs: Additional parameters to override defaults
        
    Returns:
        LinkParameters instance
    """
    params = LinkParameters(
        pt_dbm=pt_dbm,
        freq_hz=freq_band.value,
        gt_db=gt_db,
        gr_db=gr_db,
        system_temp_k=system_temp_k,
        range_km=range_km,
        elevation_deg=elevation_deg,
        data_rate_bps=data_rate_bps,
        modulation=modulation,
        coding_rate=coding_rate
    )
    
    # Apply any overrides
    for key, value in kwargs.items():
        if hasattr(params, key):
            setattr(params, key, value)
    
    return params
