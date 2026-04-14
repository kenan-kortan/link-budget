"""
Orbital Dynamics Module - TLE Propagation and Pass Prediction

Integrates with skyfield/SGP4 for orbital propagation, elevation/azimuth/range
calculations, and Doppler shift estimation for pass planning.

References:
- Hoots, F. R., & Roehrich, R. L. (1980). SPACETRACK REPORT NO. 3
- Vallado, D. A., et al. (2006). Revisiting Spacetrack Report #3
- CCSDS 502.0-B: Orbit Data Messages
"""

import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from enum import Enum

try:
    from skyfield.api import load, wgs84, EarthSatellite
    from skyfield.timelib import ts
    SKYFIELD_AVAILABLE = True
except ImportError:
    SKYFIELD_AVAILABLE = False


@dataclass
class SatellitePass:
    """Container for satellite pass predictions."""
    aos_time: datetime          # Acquisition of Signal
    los_time: datetime          # Loss of Signal
    max_elevation: float        # Maximum elevation (degrees)
    max_elevation_time: datetime
    duration_seconds: float
    min_range_km: float
    avg_range_km: float


@dataclass
class PassPrediction:
    """Detailed pass prediction with time-series data."""
    times: List[datetime]
    elevations_deg: List[float]
    azimuths_deg: List[float]
    ranges_km: List[float]
    range_rates_km_s: List[float]  # For Doppler calculation
    doppler_shift_hz: List[float]


class OrbitalElements:
    """
    TLE-based orbital element container and propagator.
    """
    
    def __init__(self, name: str, tle_line1: str, tle_line2: str):
        """
        Initialize with TLE data.
        
        Args:
            name: Satellite name
            tle_line1: TLE first line
            tle_line2: TLE second line
        """
        if not SKYFIELD_AVAILABLE:
            raise ImportError("skyfield package required for orbital propagation")
        
        self.name = name
        self.tle_line1 = tle_line1.strip()
        self.tle_line2 = tle_line2.strip()
        
        # Load TLE into skyfield satellite object
        self.satellite = EarthSatellite(tle_line1, tle_line2, name)
        
        # Time scale
        self.ts = load.timescale()
    
    def get_position_at_time(self, t: datetime) -> Dict[str, float]:
        """
        Get satellite position at specific time.
        
        Args:
            t: Time of interest
            
        Returns:
            Dictionary with range_km, elevation_deg, azimuth_deg, range_rate_km_s
        """
        # Create skyfield time
        t_sf = self.ts.from_datetime(t)
        
        # Ground station (default: equator, can be overridden)
        ground_station = wgs84.latlon(0.0, 0.0)
        
        # Difference vector
        difference = self.satellite - ground_station
        
        # Topocentric coordinates
        topocentric = difference.at(t_sf).topo()
        
        # Get apparent position
        alt, az, distance = topocentric.alt_az_el()
        
        # Range rate (numerical derivative)
        dt = timedelta(seconds=1)
        t_plus = t + dt
        t_minus = t - dt
        
        t_plus_sf = self.ts.from_datetime(t_plus)
        t_minus_sf = self.ts.from_datetime(t_minus)
        
        dist_plus = self.satellite - ground_station
        dist_minus = self.satellite - ground_station
        
        range_plus = dist_plus.at(t_plus_sf).distance().km
        range_minus = dist_minus.at(t_minus_sf).distance().km
        
        range_rate = (range_plus - range_minus) / 2.0  # km/s
        
        return {
            'range_km': distance.km,
            'elevation_deg': alt.degrees,
            'azimuth_deg': az.degrees,
            'range_rate_km_s': range_rate
        }
    
    def find_passes(
        self,
        ground_lat: float,
        ground_lon: float,
        start_time: datetime,
        end_time: datetime,
        min_elevation: float = 5.0
    ) -> List[SatellitePass]:
        """
        Find all satellite passes over a ground station.
        
        Args:
            ground_lat: Ground station latitude (degrees)
            ground_lon: Ground station longitude (degrees)
            start_time: Start of search window
            end_time: End of search window
            min_elevation: Minimum elevation for valid pass (degrees)
            
        Returns:
            List of SatellitePass objects
        """
        ground_station = wgs84.latlon(ground_lat, ground_lon)
        t_start = self.ts.from_datetime(start_time)
        t_end = self.ts.from_datetime(end_time)
        
        # Find rise/set times
        events = self.satellite.find_events(ground_station, t_start, t_end, 
                                           altitude_degrees=min_elevation)
        
        passes = []
        aos_time = None
        
        for event_time, event_type in zip(*events):
            t_dt = event_time.utc_datetime()
            
            if event_type == 0:  # Rise (AOS)
                aos_time = t_dt
            elif event_type == 1:  # Set (LOS)
                if aos_time is not None:
                    # Calculate pass details
                    pass_data = self._analyze_pass(
                        ground_station, aos_time, t_dt
                    )
                    passes.append(pass_data)
                    aos_time = None
        
        return passes
    
    def _analyze_pass(
        self,
        ground_station,
        aos_time: datetime,
        los_time: datetime
    ) -> SatellitePass:
        """Analyze a single pass to find maximum elevation and other metrics."""
        t_aos = self.ts.from_datetime(aos_time)
        t_los = self.ts.from_datetime(los_time)
        
        # Sample the pass
        n_samples = 100
        time_step = (los_time - aos_time).total_seconds() / n_samples
        
        max_el = -90
        max_el_time = aos_time
        min_range = float('inf')
        ranges = []
        
        for i in range(n_samples + 1):
            t_sample = aos_time + timedelta(seconds=i * time_step)
            t_sf = self.ts.from_datetime(t_sample)
            
            diff = self.satellite - ground_station
            topo = diff.at(t_sf).topo()
            alt, az, dist = topo.alt_az_el()
            
            el = alt.degrees
            range_km = dist.km
            ranges.append(range_km)
            
            if el > max_el:
                max_el = el
                max_el_time = t_sample
            if range_km < min_range:
                min_range = range_km
        
        duration = (los_time - aos_time).total_seconds()
        
        return SatellitePass(
            aos_time=aos_time,
            los_time=los_time,
            max_elevation=max_el,
            max_elevation_time=max_el_time,
            duration_seconds=duration,
            min_range_km=min_range,
            avg_range_km=np.mean(ranges)
        )
    
    def generate_pass_prediction(
        self,
        ground_lat: float,
        ground_lon: float,
        pass_info: SatellitePass,
        sample_interval_seconds: int = 10
    ) -> PassPrediction:
        """
        Generate detailed time-series prediction for a pass.
        
        Args:
            ground_lat: Ground station latitude
            ground_lon: Ground station longitude
            pass_info: Pass information from find_passes
            sample_interval_seconds: Sampling interval
            
        Returns:
            PassPrediction with time-series data
        """
        ground_station = wgs84.latlon(ground_lat, ground_lon)
        
        times = []
        elevations = []
        azimuths = []
        ranges = []
        range_rates = []
        doppler_shifts = []
        
        # Carrier frequency (will be set by caller)
        freq_hz = 2.5e9  # Default S-band
        
        current_time = pass_info.aos_time
        while current_time <= pass_info.los_time:
            pos = self.get_position_at_time(current_time)
            
            times.append(current_time)
            elevations.append(pos['elevation_deg'])
            azimuths.append(pos['azimuth_deg'])
            ranges.append(pos['range_km'])
            range_rates.append(pos['range_rate_km_s'])
            
            # Doppler shift: f_d = -f_c * (v_r / c)
            c = 299792.458  # km/s
            doppler = -freq_hz * (pos['range_rate_km_s'] / c)
            doppler_shifts.append(doppler)
            
            current_time += timedelta(seconds=sample_interval_seconds)
        
        return PassPrediction(
            times=times,
            elevations_deg=elevations,
            azimuths_deg=azimuths,
            ranges_km=ranges,
            range_rates_km_s=range_rates,
            doppler_shift_hz=doppler_shifts
        )


# Example TLEs for common satellites
EXAMPLE_TLES = {
    'ISS': (
        "ISS (ZARYA)",
        "1 25544U 98067A   24001.00000000  .00010000  00000-0  18000-3 0  9990",
        "2 25544  51.6400 200.0000 0007000  0.0000  0.0000 15.50000000000000"
    ),
    'NOAA_18': (
        "NOAA 18",
        "1 28654U 05018A   24001.00000000  .00000500  00000-0  50000-4 0  9990",
        "2 28654  99.0000 100.0000 0014000  0.0000  0.0000 14.10000000000000"
    ),
    'CUBESAT_EXAMPLE': (
        "CUBESAT-1",
        "1 40000U 14000A   24001.00000000  .00020000  00000-0  10000-3 0  9990",
        "2 40000  45.0000 150.0000 0020000  0.0000  0.0000 15.00000000000000"
    )
}


def create_satellite_from_tle(name: str, line1: str, line2: str) -> OrbitalElements:
    """
    Factory function to create OrbitalElements from TLE.
    
    Args:
        name: Satellite name
        line1: TLE line 1
        line2: TLE line 2
        
    Returns:
        OrbitalElements instance
    """
    return OrbitalElements(name, line1, line2)


def create_example_satellite(sat_name: str = 'CUBESAT_EXAMPLE') -> OrbitalElements:
    """
    Create satellite from example TLE database.
    
    Args:
        sat_name: Name from EXAMPLE_TLES dictionary
        
    Returns:
        OrbitalElements instance
    """
    if sat_name not in EXAMPLE_TLES:
        raise ValueError(f"Unknown satellite: {sat_name}")
    
    data = EXAMPLE_TLES[sat_name]
    return OrbitalElements(data[0], data[1], data[2])


def calculate_doppler_correction(
    range_rate_km_s: float,
    carrier_freq_hz: float
) -> float:
    """
    Calculate Doppler frequency correction.
    
    Args:
        range_rate_km_s: Range rate (positive = increasing range)
        carrier_freq_hz: Carrier frequency (Hz)
        
    Returns:
        Doppler shift in Hz (negative = redshift)
    """
    c = 299792.458  # Speed of light in km/s
    doppler_hz = -carrier_freq_hz * (range_rate_km_s / c)
    return doppler_hz


def estimate_pass_link_window(
    pass_info: SatellitePass,
    min_elevation: float = 10.0,
    peak_margin_db: float = 10.0,
    margin_threshold_db: float = 3.0
) -> Tuple[datetime, datetime, float]:
    """
    Estimate useful communication window during a pass.
    
    Assumes link margin varies with elevation (lower elevation = higher path loss).
    
    Args:
        pass_info: Satellite pass information
        min_elevation: Minimum operational elevation
        peak_margin_db: Expected link margin at peak elevation
        margin_threshold_db: Minimum acceptable margin
        
    Returns:
        Tuple of (window_start, window_end, available_duration_minutes)
    """
    # Simplified model: margin increases linearly with elevation up to peak
    # This is approximate - actual calculation requires full link budget
    
    aos = pass_info.aos_time
    los = pass_info.los_time
    peak_time = pass_info.max_elevation_time
    peak_el = pass_info.max_elevation
    
    # Total pass duration
    total_duration = pass_info.duration_seconds
    
    # Elevation at which margin drops below threshold
    # Assuming margin ~ elevation^2 (rough approximation for low elevations)
    if peak_el > min_elevation:
        el_threshold = min_elevation + (peak_el - min_elevation) * np.sqrt(
            margin_threshold_db / peak_margin_db
        )
    else:
        el_threshold = min_elevation
    
    # Estimate window as fraction of total pass
    if peak_el > el_threshold:
        window_fraction = np.sqrt(1 - (el_threshold / peak_el)**2)
        window_duration = total_duration * window_fraction
    else:
        window_duration = 0
    
    # Center window around peak
    half_window = timedelta(seconds=window_duration / 2)
    window_start = peak_time - half_window
    window_end = peak_time + half_window
    
    # Clamp to pass boundaries
    window_start = max(window_start, aos)
    window_end = min(window_end, los)
    
    available_minutes = (window_end - window_start).total_seconds() / 60.0
    
    return window_start, window_end, available_minutes
