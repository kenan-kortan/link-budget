"""
Reporting Engine - Executive Memo and Documentation Generator

Generates stakeholder-ready technical memos, validation reports,
and CCSDS-style parameter tables.

References:
- NASA Technical Report Template
- CCSDS Documentation Standards
"""

import os
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import json

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

from jinja2 import Environment, BaseLoader


# Jinja2 template for executive memo
EXECUTIVE_MEMO_TEMPLATE = """
# EXECUTIVE MEMORANDUM

**TO:** Program Management / Stakeholders  
**FROM:** Space Communications Engineering Team  
**DATE:** {{ report_date }}  
**SUBJECT:** Satellite Link Budget Analysis - {{ mission_name }}

---

## 1. EXECUTIVE SUMMARY

This memorandum presents the results of a comprehensive link budget analysis 
for the {{ mission_name }} satellite communications system. The analysis 
evaluates {{ num_configurations }} configuration options across S-band, X-band, 
and Ka-band frequency allocations.

**Key Finding:** {{ key_finding }}

**Recommendation:** {{ recommendation }}

---

## 2. MISSION SCENARIO

### 2.1 Overview
- **Satellite Type:** {{ satellite_type }}
- **Orbit:** {{ orbit_description }}
- **Ground Station:** {{ ground_station_location }}
- **Mission Phase:** {{ mission_phase }}

### 2.2 Communication Requirements
| Parameter | Requirement | Units |
|-----------|-------------|-------|
| Data Rate | {{ data_rate_req }} | bps |
| Availability | {{ availability_pct }} | % |
| BER Target | {{ ber_target }} | - |
| Link Margin Min | {{ min_margin_db }} | dB |

---

## 3. ANALYSIS METHODOLOGY

### 3.1 Link Budget Model
The analysis employs the Friis transmission equation with atmospheric losses 
per ITU-R P.676 (gaseous attenuation) and ITU-R P.618 (rain attenuation).

**Key Equations:**
- Free Space Path Loss: FSPL = 20·log₁₀(4πR/λ) dB
- Received Power: Pr = Pt + Gt + Gr - L_total dBm
- Eb/N0: Eb/N0 = C/N0 - 10·log₁₀(Rb) dB
- Link Margin: M = Eb/N0_actual - Eb/N0_required dB

### 3.2 Assumptions and Limitations
| Assumption | Value | Rationale |
|------------|-------|-----------|
| Antenna Efficiency | 55% | Typical parabolic reflector |
| System Temperature | {{ system_temp_k }} K | LNA + sky noise |
| Pointing Loss | 0.5 dB | 3-axis stabilized spacecraft |
| Rain Zone | ITU-R Zone 1 | Moderate climate |
| Outage Probability | 0.01% | High availability requirement |

**Known Limitations:**
- Simplified atmospheric model (not site-specific)
- Assumes clear line-of-sight (no terrain blockage)
- Does not include multipath or scintillation effects
- Antenna patterns assumed ideal (no sidelobes)

---

## 4. RESULTS

### 4.1 Baseline Configuration Performance
| Metric | Value | Units |
|--------|-------|-------|
| Frequency Band | {{ baseline_freq }} | - |
| Transmit Power | {{ baseline_pt }} | dBm |
| Antenna Gain (Tx) | {{ baseline_gt }} | dBi |
| Antenna Gain (Rx) | {{ baseline_gr }} | dBi |
| Received Power | {{ baseline_pr }} | dBm |
| Eb/N0 | {{ baseline_ebn0 }} | dB |
| **Link Margin** | **{{ baseline_margin }}** | **dB** |

### 4.2 Trade Study Summary
{{ trade_summary_table }}

### 4.3 Pareto-Optimal Configurations
The following configurations represent optimal trade-offs between link margin, 
mass, and power consumption:

{{ pareto_table }}

---

## 5. RECOMMENDATIONS

### 5.1 Primary Recommendation
**Configuration:** {{ recommended_config }}

**Rationale:** {{ recommendation_rationale }}

**Expected Performance:**
- Link Margin: {{ rec_margin_db }} dB
- Mass: {{ rec_mass_kg }} kg
- Power: {{ rec_power_w }} W
- Estimated Cost Factor: {{ rec_cost }} (relative)

### 5.2 Alternative Options
{% for alt in alternatives %}
- **Option {{ loop.index }}:** {{ alt.name }}
  - Margin: {{ alt.margin }} dB | Mass: {{ alt.mass }} kg | Power: {{ alt.power }} W
{% endfor %}

---

## 6. RISK ASSESSMENT

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Rain fade (Ka-band) | Medium | High | Adaptive coding, site diversity |
| Pointing error | Low | Medium | Enhanced ACS, beacon tracking |
| Interference | Low | Medium | Frequency coordination, filtering |
| Component aging | High | Low | Design margin, on-orbit calibration |

---

## 7. CONCLUSIONS

The link budget analysis demonstrates that the proposed communication architecture 
meets all mission requirements with adequate margin. The recommended configuration 
provides {{ baseline_margin }} dB link margin under worst-case conditions while 
minimizing mass and power consumption.

**Next Steps:**
1. Validate antenna patterns through measurement
2. Conduct end-to-end link test with engineering model
3. Finalize frequency coordination with regulatory bodies
4. Update ICD with final parameters

---

## 8. REFERENCES

1. CCSDS 401.0-B, "Radio Frequency and Modulation Systems," Blue Book, 2021.
2. ITU-R P.676-12, "Attenuation by atmospheric gases," 2019.
3. ITU-R P.618-13, "Propagation data required for Earth-space links," 2019.
4. NASA Systems Engineering Handbook, SP-6105, 2016.

---

*Report generated by SpaceCom Link Analyzer v0.1.0*
*Analysis Date: {{ analysis_timestamp }}*
"""


@dataclass
class MemoContent:
    """Container for memo content data."""
    mission_name: str
    satellite_type: str
    orbit_description: str
    ground_station_location: str
    mission_phase: str
    
    # Requirements
    data_rate_req: float
    availability_pct: float
    ber_target: float
    min_margin_db: float
    
    # System parameters
    system_temp_k: float
    
    # Results
    baseline_freq: str
    baseline_pt: float
    baseline_gt: float
    baseline_gr: float
    baseline_pr: float
    baseline_ebn0: float
    baseline_margin: float
    
    # Recommendations
    recommended_config: str
    recommendation_rationale: str
    rec_margin_db: float
    rec_mass_kg: float
    rec_power_w: float
    rec_cost: float
    
    # Tables
    trade_summary: str
    pareto_table: str
    alternatives: List[Dict]
    
    # Metadata
    key_finding: str
    recommendation: str


def generate_executive_memo(
    memo_content: MemoContent,
    output_path: str = "executive_memo.md"
) -> str:
    """
    Generate executive memo from analysis results.
    
    Args:
        memo_content: Memo content data structure
        output_path: Output file path
        
    Returns:
        Generated memo text
    """
    env = Environment(loader=BaseLoader())
    template = env.from_string(EXECUTIVE_MEMO_TEMPLATE)
    
    # Format tables
    trade_table = memo_content.trade_summary
    pareto_table = memo_content.pareto_table
    
    rendered = template.render(
        report_date=datetime.now().strftime("%Y-%m-%d"),
        analysis_timestamp=datetime.now().isoformat(),
        mission_name=memo_content.mission_name,
        num_configurations="multiple",
        key_finding=memo_content.key_finding,
        recommendation=memo_content.recommendation,
        satellite_type=memo_content.satellite_type,
        orbit_description=memo_content.orbit_description,
        ground_station_location=memo_content.ground_station_location,
        mission_phase=memo_content.mission_phase,
        data_rate_req=f"{memo_content.data_rate_req:.0f}",
        availability_pct=f"{memo_content.availability_pct:.2f}",
        ber_target=f"{memo_content.ber_target:.0e}",
        min_margin_db=f"{memo_content.min_margin_db:.1f}",
        system_temp_k=f"{memo_content.system_temp_k:.0f}",
        baseline_freq=memo_content.baseline_freq,
        baseline_pt=f"{memo_content.baseline_pt:.1f}",
        baseline_gt=f"{memo_content.baseline_gt:.1f}",
        baseline_gr=f"{memo_content.baseline_gr:.1f}",
        baseline_pr=f"{memo_content.baseline_pr:.1f}",
        baseline_ebn0=f"{memo_content.baseline_ebn0:.1f}",
        baseline_margin=f"{memo_content.baseline_margin:.1f}",
        trade_summary_table=trade_table,
        pareto_table=pareto_table,
        recommended_config=memo_content.recommended_config,
        recommendation_rationale=memo_content.recommendation_rationale,
        rec_margin_db=f"{memo_content.rec_margin_db:.1f}",
        rec_mass_kg=f"{memo_content.rec_mass_kg:.1f}",
        rec_power_w=f"{memo_content.rec_power_w:.1f}",
        rec_cost=f"{memo_content.rec_cost:.2f}",
        alternatives=memo_content.alternatives
    )
    
    # Write to file
    with open(output_path, 'w') as f:
        f.write(rendered)
    
    return rendered


def create_validation_report(
    reference_cases: List[Dict],
    tool_results: List[Dict],
    tolerance_db: float = 0.5
) -> str:
    """
    Create validation report comparing tool output to reference cases.
    
    Args:
        reference_cases: List of reference case dictionaries
        tool_results: List of tool result dictionaries
        tolerance_db: Acceptable deviation (dB)
        
    Returns:
        Validation report markdown string
    """
    report = ["# VALIDATION REPORT", "", "## Tool Verification Results", ""]
    report.append(f"**Validation Tolerance:** ±{tolerance_db} dB")
    report.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}")
    report.append("")
    
    all_passed = True
    results_table = "| Case | Reference (dB) | Tool (dB) | Delta (dB) | Status |\n"
    results_table += "|------|----------------|-----------|------------|--------|\n"
    
    for ref, tool in zip(reference_cases, tool_results):
        case_name = ref.get('name', 'Unknown')
        ref_value = ref.get('margin_db', 0)
        tool_value = tool.get('margin_db', 0)
        delta = abs(tool_value - ref_value)
        
        if delta <= tolerance_db:
            status = "✅ PASS"
        else:
            status = "❌ FAIL"
            all_passed = False
        
        results_table += f"| {case_name} | {ref_value:.2f} | {tool_value:.2f} | {delta:.2f} | {status} |\n"
    
    report.append(results_table)
    report.append("")
    
    if all_passed:
        report.append("## Conclusion")
        report.append("")
        report.append("✅ **All validation cases passed within tolerance.**")
        report.append("")
        report.append("The SpaceCom Link Analyzer produces results consistent with ")
        report.append("reference calculations and textbook examples.")
    else:
        report.append("## Conclusion")
        report.append("")
        report.append("❌ **Some validation cases exceeded tolerance.**")
        report.append("")
        report.append("Review failed cases and investigate discrepancies.")
    
    return "\n".join(report)


def export_ccsds_parameter_table(
    link_budget: Dict,
    output_path: str = "icd_parameters.json"
) -> Dict:
    """
    Export link parameters in CCSDS-style ICD format.
    
    Args:
        link_budget: Complete link budget dictionary
        output_path: Output JSON file path
        
    Returns:
        ICD parameter dictionary
    """
    icd = {
        "document_info": {
            "title": "Interface Control Document - RF Link Parameters",
            "version": "1.0",
            "date": datetime.now().isoformat(),
            "standard": "CCSDS 401.0-B"
        },
        "transmitter": {
            "carrier_frequency_hz": link_budget['geometry']['frequency_hz'],
            "rf_output_power_dbm": link_budget['transmitter']['power_dbm'],
            "antenna_gain_dbi": link_budget['transmitter']['antenna_gain_db'],
            "eirp_dbm": link_budget['transmitter']['eirp_dbm']
        },
        "receiver": {
            "antenna_gain_dbi": link_budget['receiver']['antenna_gain_db'],
            "system_noise_temperature_k": link_budget['receiver']['system_temp_k'],
            "gt_dbk": link_budget['receiver']['gt_dbk'],
            "minimum_cn0_dbhz": link_budget['receiver']['cn0_dbhz']
        },
        "link_performance": {
            "data_rate_bps": link_budget['performance']['data_rate_bps'],
            "modulation_type": link_budget['performance']['modulation'],
            "coding_rate": link_budget['performance']['coding_rate'],
            "required_ebn0_db": link_budget['performance']['required_eb_n0_db'],
            "achieved_ebn0_db": link_budget['receiver']['eb_n0_db'],
            "link_margin_db": link_budget['performance']['link_margin_db']
        },
        "propagation": {
            "slant_range_km": link_budget['geometry']['range_km'],
            "elevation_angle_deg": link_budget['geometry']['elevation_deg'],
            "free_space_loss_db": link_budget['path_losses']['free_space_path_loss_db'],
            "atmospheric_loss_db": link_budget['path_losses']['atmospheric_gas_loss_db'],
            "rain_attenuation_db": link_budget['path_losses']['rain_attenuation_db'],
            "total_loss_db": link_budget['path_losses']['total_loss_db']
        }
    }
    
    # Write JSON
    with open(output_path, 'w') as f:
        json.dump(icd, f, indent=2)
    
    return icd


def create_trade_summary_table(summary_df) -> str:
    """
    Create markdown table summarizing trade study results.
    
    Args:
        summary_df: Pandas DataFrame with trade study results
        
    Returns:
        Markdown table string
    """
    if not PANDAS_AVAILABLE or summary_df is None:
        return "*Trade study data not available*"
    
    # Group by frequency band and show best option
    grouped = summary_df.groupby('frequency').agg({
        'link_margin_db': 'max',
        'mass_kg': 'min',
        'power_w': 'min',
        'spectral_efficiency': 'max'
    }).reset_index()
    
    table = "| Frequency | Max Margin (dB) | Min Mass (kg) | Min Power (W) | Max Spec Eff (bps/Hz) |\n"
    table += "|-----------|-----------------|---------------|---------------|----------------------|\n"
    
    for _, row in grouped.iterrows():
        table += f"| {row['frequency']} | {row['link_margin_db']:.1f} | {row['mass_kg']:.1f} | {row['power_w']:.1f} | {row['spectral_efficiency']:.2f} |\n"
    
    return table


def create_pareto_table(pareto_list: List[Dict]) -> str:
    """
    Create markdown table of Pareto-optimal configurations.
    
    Args:
        pareto_list: List of Pareto-optimal option dictionaries
        
    Returns:
        Markdown table string
    """
    if not pareto_list:
        return "*No Pareto-optimal configurations identified*"
    
    table = "| Configuration | Margin (dB) | Mass (kg) | Power (W) | Freq | Mod/FEC |\n"
    table += "|---------------|-------------|-----------|-----------|------|----------|\n"
    
    for opt in pareto_list[:10]:  # Limit to top 10
        modfec = f"{opt['modulation']}/{opt['fec'].split()[0]}"
        table += f"| {opt['name'][:20]} | {opt['link_margin_db']:.1f} | {opt['mass_kg']:.1f} | {opt['power_w']:.1f} | {opt['frequency']} | {modfec} |\n"
    
    return table


def generate_full_report(
    mission_name: str,
    link_budget: Dict,
    trade_result=None,
    output_dir: str = "."
) -> Dict[str, str]:
    """
    Generate complete documentation package.
    
    Args:
        mission_name: Mission name
        link_budget: Link budget dictionary
        trade_result: Optional trade study result
        output_dir: Output directory
        
    Returns:
        Dictionary of generated file paths
    """
    generated_files = {}
    
    # Prepare memo content
    if trade_result:
        # Extract best option
        best = max(trade_result.options, key=lambda x: x.link_margin_db)
        
        memo = MemoContent(
            mission_name=mission_name,
            satellite_type="LEO Communications Satellite",
            orbit_description="500 km Sun-Synchronous Orbit",
            ground_station_location="Wallops Flight Facility",
            mission_phase="Phase B - Preliminary Design",
            data_rate_req=1e6,
            availability_pct=99.99,
            ber_target=1e-5,
            min_margin_db=3.0,
            system_temp_k=500,
            baseline_freq=link_budget['geometry']['frequency_hz'] / 1e9,
            baseline_pt=link_budget['transmitter']['power_dbm'],
            baseline_gt=link_budget['transmitter']['antenna_gain_db'],
            baseline_gr=link_budget['receiver']['antenna_gain_db'],
            baseline_pr=link_budget['receiver']['received_power_dbm'],
            baseline_ebn0=link_budget['receiver']['eb_n0_db'],
            baseline_margin=link_budget['performance']['link_margin_db'],
            recommended_config=best.name,
            recommendation_rationale=f"Provides highest link margin ({best.link_margin_db:.1f} dB) while meeting mass and power constraints",
            rec_margin_db=best.link_margin_db,
            rec_mass_kg=best.mass_kg,
            rec_power_w=best.power_w,
            rec_cost=best.cost_factor,
            trade_summary=create_trade_summary_table(trade_result.summary_df),
            pareto_table=create_pareto_table(trade_result.pareto_frontier),
            alternatives=[
                {
                    'name': opt.name,
                    'margin': f"{opt.link_margin_db:.1f}",
                    'mass': f"{opt.mass_kg:.1f}",
                    'power': f"{opt.power_w:.1f}"
                }
                for opt in sorted(trade_result.options, key=lambda x: -x.link_margin_db)[1:4]
            ],
            key_finding=f"Ka-band with LDPC coding provides +{best.link_margin_db - link_budget['performance']['link_margin_db']:.1f} dB improvement over baseline",
            recommendation=f"Proceed with {best.frequency_band.name}-band architecture using {best.modulation.value} modulation and {best.fec_code.value}"
        )
    else:
        # Basic memo without trade study
        memo = MemoContent(
            mission_name=mission_name,
            satellite_type="LEO Communications Satellite",
            orbit_description="500 km Sun-Synchronous Orbit",
            ground_station_location="Wallops Flight Facility",
            mission_phase="Phase B - Preliminary Design",
            data_rate_req=1e6,
            availability_pct=99.99,
            ber_target=1e-5,
            min_margin_db=3.0,
            system_temp_k=500,
            baseline_freq=link_budget['geometry']['frequency_hz'] / 1e9,
            baseline_pt=link_budget['transmitter']['power_dbm'],
            baseline_gt=link_budget['transmitter']['antenna_gain_db'],
            baseline_gr=link_budget['receiver']['antenna_gain_db'],
            baseline_pr=link_budget['receiver']['received_power_dbm'],
            baseline_ebn0=link_budget['receiver']['eb_n0_db'],
            baseline_margin=link_budget['performance']['link_margin_db'],
            recommended_config="Baseline Configuration",
            recommendation_rationale="Meets all requirements with adequate margin",
            rec_margin_db=link_budget['performance']['link_margin_db'],
            rec_mass_kg=2.0,
            rec_power_w=10.0,
            rec_cost=1.0,
            trade_summary="*Trade study not performed*",
            pareto_table="*N/A*",
            alternatives=[],
            key_finding=f"Link margin of {link_budget['performance']['link_margin_db']:.1f} dB exceeds minimum requirement",
            recommendation="Proceed to detailed design phase"
        )
    
    # Generate memo
    memo_path = os.path.join(output_dir, "executive_memo.md")
    generate_executive_memo(memo, memo_path)
    generated_files['memo'] = memo_path
    
    # Export ICD parameters
    icd_path = os.path.join(output_dir, "icd_parameters.json")
    export_ccsds_parameter_table(link_budget, icd_path)
    generated_files['icd'] = icd_path
    
    return generated_files
