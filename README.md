# SpaceCom Link Analyzer

**Satellite Link Budget & Trade Study Tool for LEO/GEO Communications**

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python-based engineering tool that calculates, visualizes, and optimizes RF link budgets for satellite communications. Supports trade studies across frequency bands, modulation schemes, antenna sizes, and coding schemes per CCSDS/ITU-R standards.

## 🎯 Overview

SpaceCom Link Analyzer provides:
- **Link Budget Engine**: Friis transmission, G/T, Eb/N0, link margin, BER calculations
- **Orbital Dynamics**: TLE propagation, elevation/range vs. time, Doppler estimation
- **Modulation & FEC Library**: BER curves for BPSK/QPSK/8PSK, CCSDS coding gains
- **Trade Study Module**: Parameter sweeps with Pareto frontier analysis
- **Reporting Engine**: NASA-style executive memos and CCSDS ICD exports
- **Validation Framework**: Unit tests with ±0.5 dB accuracy requirements

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/spacecom-link-analyzer.git
cd spacecom-link-analyzer

# Install dependencies
pip install -r requirements.txt
```

### Core Dependencies
- `numpy`, `scipy` - Numerical computing
- `matplotlib` - Visualization
- `skyfield`, `sgp4` - Orbital propagation
- `pandas` - Data analysis
- `pytest` - Testing framework
- `jinja2` - Report generation

## 🚀 Quick Start

### Basic Link Budget Calculation

```python
from src.link_budget import create_link_params, LinkBudgetCalculator, FrequencyBand, ModulationType
from src.modulation_fec import FECCode, required_eb_n0_for_ber

# Define link parameters
params = create_link_params(
    pt_dbm=30.0,              # 1W transmit power
    freq_band=FrequencyBand.S, # S-band (2.5 GHz)
    gt_db=2.0,                # Dipole antenna
    gr_db=35.0,               # Ground station
    system_temp_k=500.0,
    range_km=800.0,           # LEO range
    elevation_deg=45.0,
    data_rate_bps=1e6,
    modulation=ModulationType.QPSK,
    coding_rate=0.5
)

# Calculate budget
calc = LinkBudgetCalculator(params)
required_ebn0 = required_eb_n0_for_ber(1e-5, FECCode.LDPC_RATE_1_2, "QPSK")
budget = calc.compute_full_budget(required_ebn0)

print(f"Link Margin: {budget['performance']['link_margin_db']:.1f} dB")
```

### Run Trade Study

```python
from src.trade_study import run_trade_study

result = run_trade_study(
    base_params=params,
    range_km=800.0,
    constraints={'min_margin_db': 3.0, 'max_mass_kg': 5.0}
)

print(result.recommendations)
```

### Generate Reports

```python
from src.reporting import generate_full_report

files = generate_full_report(
    mission_name="CubeSat Demo",
    link_budget=budget,
    trade_result=result,
    output_dir="./docs"
)
```

## 📁 Project Structure

```
spacecom-link-analyzer/
├── src/
│   ├── __init__.py
│   ├── link_budget.py      # Core RF calculations
│   ├── modulation_fec.py   # BER curves, coding gains
│   ├── orbital_dynamics.py # TLE propagation, pass prediction
│   ├── trade_study.py      # Parameter sweeps, Pareto analysis
│   └── reporting.py        # Memo generation, ICD export
├── tests/
│   └── test_link_analyzer.py  # Unit tests (18 tests)
├── notebooks/
│   └── cubesat_sband_downlink.ipynb  # End-to-end example
├── docs/
│   ├── executive_memo.md   # Generated stakeholder memo
│   ├── icd_parameters.json # CCSDS-style parameter table
│   └── validation_report.md # V&V results
├── requirements.txt
└── README.md
```

## 🔧 Features

### Link Budget Engine
- **Friis Transmission Equation**: Received power calculation
- **Noise Analysis**: G/T, C/N0, Eb/N0
- **Loss Models**:
  - Free space path loss
  - Atmospheric gas attenuation (ITU-R P.676)
  - Rain attenuation (ITU-R P.618)
  - Pointing, polarization, implementation losses

### Modulation & FEC
| Modulation | Bits/Symbol | Typical Eb/N0 @ BER=1e-5 |
|------------|-------------|--------------------------|
| BPSK/QPSK  | 1-2         | 9.6 dB (uncoded) |
| 8PSK       | 3           | ~12 dB (uncoded) |

| FEC Code | Rate | Coding Gain | Eb/N0 @ BER=1e-5 |
|----------|------|-------------|------------------|
| RS(255,223) | 0.87 | 5.8 dB | 5.8 dB |
| LDPC 1/2 | 0.5 | 8.5 dB | 1.0 dB |
| Turbo 1/2 | 0.5 | 9.0 dB | 0.5 dB |

### Trade Study Capabilities
- **Frequency Bands**: S, X, Ka (expandable)
- **Antenna Sizes**: 0.3m to 3m+
- **FEC Schemes**: RS, LDPC, Turbo codes
- **Optimization**: Pareto frontiers for margin vs. mass/power/cost

### Validation
All core equations validated against:
- Textbook examples (FSPL within ±0.1 dB)
- Reference link budgets (margin within ±0.5 dB)
- Physics sanity checks (scaling laws)

Run tests:
```bash
pytest tests/ -v
```

## 📊 Example Output

### Link Budget Summary
```
TRANSMITTER:
  Power: 30.0 dBm
  Antenna Gain: 2.0 dBi
  EIRP: 32.0 dBm

PATH LOSSES:
  Free Space Path Loss: 157.42 dB
  Atmospheric Gas Loss: 0.05 dB
  Rain Attenuation: 0.10 dB
  Total Loss: 159.27 dB

RECEIVER:
  G/T: 8.0 dB/K
  Received Power: -92.27 dBm
  Eb/N0: 7.73 dB

PERFORMANCE:
  Required Eb/N0: 5.0 dB
  Link Margin: 2.73 dB
```

### Trade Study Recommendation
```
• Highest margin: Ka_QPSK_LDPC_1.0m_33dBm (12.4 dB)
• Lowest mass: S_BPSK_RS_0.3m_27dBm (0.2 kg)
• Recommended upgrade: X_QPSK_LDPC_0.5m_30dBm (+3.2 dB vs baseline)
```

## 🎓 Job Alignment

This tool demonstrates competencies for **Space Communications Engineer** roles:

| Requirement | Implementation |
|-------------|----------------|
| Technical Analysis | Link engine + trade studies provide quantitative decision support |
| Interface Management | Parameter dictionary + assumption tracking acts as lightweight ICD |
| V&V Strategy | Built-in validation framework mirrors mission verification planning |
| Stakeholder Communication | Executive memo format translates specs → recommendations |
| NASA Lifecycle | Memo structure mirrors Phase B/C review documentation |

## 📝 Documentation

- **Executive Memo**: `docs/executive_memo.md` - Stakeholder-ready summary
- **ICD Parameters**: `docs/icd_parameters.json` - CCSDS-style parameter table
- **Validation Report**: `docs/validation_report.md` - Test coverage & reference cases
- **Jupyter Notebook**: `notebooks/cubesat_sband_downlink.ipynb` - Annotated walkthrough

## ⚠️ Assumptions & Limitations

### Documented Assumptions
- Antenna efficiency: 55% (typical parabolic reflector)
- System temperature: 500 K (LNA + sky noise contribution)
- Pointing loss: 0.5 dB (3-axis stabilized spacecraft)
- Rain zone: ITU-R Zone 1 (moderate climate)
- Outage probability: 0.01%

### Known Limitations
- Simplified atmospheric model (not site-specific)
- Assumes clear line-of-sight (no terrain blockage)
- Does not include multipath or scintillation effects
- Antenna patterns assumed ideal (no sidelobes)
- No interference analysis included

### Extensions for Flight Projects
1. Site-specific atmospheric data (MERRA-2, local radiosonde)
2. Real antenna pattern integration (.ant files)
3. Ionospheric scintillation models (WBMOD)
4. Interference analysis (ITU-R S.1721)
5. ACM (Adaptive Coding & Modulation) closed-loop simulation

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=html

# Run specific test class
pytest tests/test_link_analyzer.py::TestLinkBudgetEquations -v
```

**Test Coverage**: 18 tests covering:
- Link budget equations (5 tests)
- BER calculations (4 tests)
- Reference case validation (2 tests)
- Antenna gain estimation (3 tests)
- Validation framework (2 tests)
- Integration tests (2 tests)

## 📄 License

MIT License - see LICENSE file for details.

## 👤 Author

Developed by Space Communications Engineer for demonstrating RF analysis, systems engineering, and technical communication skills.

## 🔗 References

1. CCSDS 401.0-B, "Radio Frequency and Modulation Systems," Blue Book, 2021.
2. ITU-R P.676-12, "Attenuation by atmospheric gases," 2019.
3. ITU-R P.618-13, "Propagation data required for Earth-space links," 2019.
4. NASA Systems Engineering Handbook, SP-6105, 2016.
5. Proakis, J.G., "Digital Communications," 5th ed., McGraw-Hill, 2008.

---

*Generated by SpaceCom Link Analyzer v0.1.0*
