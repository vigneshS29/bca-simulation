# BCA (Binary Collision Approximation) Simulation using ASE

This repository contains a comprehensive BCA simulation framework using the Atomic Simulation Environment (ASE) for studying ion beam interactions with materials. The code simulates multiple ion impacts on a substrate using molecular dynamics and provides detailed analysis of sputtering, displacement damage, and energy deposition.

## Features

- **Multiple Ion Impacts**: Simulate sequential or simultaneous ion impacts
- **Realistic Potentials**: Uses MACE (Machine Learning Atomic Cluster Expansion) or EMT calculators
- **Comprehensive Analysis**: 
  - Sputter yield calculation
  - Displacement damage analysis
  - Energy deposition tracking
  - Damage depth profiling
- **Flexible Configuration**: Easy-to-modify parameters and preset configurations
- **Visualization**: Automatic generation of damage depth profiles
- **Thermalization**: System cooling between impacts for realistic simulations

## Files

- `bca.py` - Original enhanced BCA simulation script
- `bca_config.py` - Configuration file with parameters and presets
- `bca_main.py` - Main script with command-line interface
- `README.md` - This documentation file

## Installation

### Prerequisites

```bash
pip install ase numpy matplotlib torch
```

### Optional: MACE Calculator

For more accurate simulations, install MACE:

```bash
pip install mace
```

## Quick Start

### Basic Usage

Run the simulation with default parameters:

```bash
python bca_main.py
```

### Using Presets

Run with predefined configurations:

```bash
# Hydrogen implantation in silicon
python bca_main.py --preset hydrogen_implantation

# Helium sputtering of carbon
python bca_main.py --preset helium_sputtering

# Heavy ion damage in iron
python bca_main.py --preset heavy_ion_damage

# Low energy etching
python bca_main.py --preset low_energy_etching
```

### Custom Parameters

Override specific parameters:

```bash
python bca_main.py --ions 20 --energy 1000 --target Si --ion-species H --theta 0
```

### Command-line Options

- `--preset`: Use predefined configuration
- `--ions`: Number of ions to simulate
- `--energy`: Ion energy in eV
- `--target`: Target material (C, Si, Fe, etc.)
- `--ion-species`: Ion species (H, He, Ar, etc.)
- `--theta`: Beam polar angle in degrees (0 = normal incidence)
- `--phi`: Beam azimuthal angle in degrees
- `--simultaneous`: Use simultaneous impacts instead of sequential

## Configuration

### Main Parameters (bca_config.py)

```python
# Ion beam parameters
n_ions = 10                    # Number of ions
ion_symbol = 'H'               # Ion species
target_symbol = 'C'            # Target material
ion_energy_eV = 500.0          # Ion energy (eV)
beam_theta_deg = 30.0          # Polar angle (degrees)
beam_phi_deg = 45.0            # Azimuthal angle (degrees)

# Simulation parameters
timestep = 1.0                 # MD timestep (fs)
nsteps = 2000                  # MD steps per impact
sequential_impacts = True      # Sequential vs simultaneous impacts
cooling_steps = 500            # Cooling steps between impacts
temperature = 300              # Thermalization temperature (K)
```

### Available Materials

The code supports common materials with appropriate lattice constants and crystal structures:

- **C**: Diamond (fcc, a=3.6 Å)
- **Si**: Silicon (diamond, a=5.43 Å)
- **Fe**: Iron (bcc, a=2.87 Å)
- **Cu**: Copper (fcc, a=3.61 Å)
- **Al**: Aluminum (fcc, a=4.05 Å)
- **Au**: Gold (fcc, a=4.08 Å)
- **W**: Tungsten (bcc, a=3.16 Å)

## Output Files

The simulation generates several output files:

- `final.xyz` - Final atomic structure
- `damage_profile.png` - Damage depth profile plot
- `bca_results.npz` - Detailed results (numpy archive)
- `traj.xyz` - Trajectory file (if enabled)

## Analysis Features

### Sputter Yield
Calculates the number of target atoms ejected per incident ion.

### Displacement Damage
Identifies atoms that have moved beyond a threshold distance from their initial positions.

### Energy Deposition
Tracks energy transfer from ions to the substrate during each impact.

### Damage Depth Profile
Analyzes damage distribution as a function of depth in the material.

## Example Results

```
==================================================
BCA SIMULATION RESULTS
==================================================

--- Overall Statistics ---
Total ions: 10
Total sputtered atoms: 15
Total displaced atoms: 42
Average sputter yield: 1.500 atoms/ion
Average displacement yield: 4.200 atoms/ion

--- Per-Impact Statistics ---
Sputter yield range: 0 - 3 atoms/ion
Displacement yield range: 2 - 7 atoms/ion
Average energy deposition: 245.3 ± 67.8 eV
```

## Advanced Usage

### Custom Material Properties

Add new materials to `bca_config.py`:

```python
lattice_constants['NewMaterial'] = 4.0
crystal_structures['NewMaterial'] = 'fcc'
```

### Batch Simulations

Run multiple simulations with different parameters:

```python
from bca_main import run_bca_simulation
from bca_config import get_preset_config

# Run different presets
for preset in ['hydrogen_implantation', 'helium_sputtering']:
    config = get_preset_config(preset)
    results = run_bca_simulation(config)
```

### Analysis of Results

Load and analyze saved results:

```python
import numpy as np

# Load results
data = np.load('bca_results.npz')
impact_results = data['impact_results']
damage_profile = data['damage_profile']
z_centers = data['z_centers']

# Analyze per-impact statistics
sputter_yields = [r['sputtered_count'] for r in impact_results]
print(f"Average sputter yield: {np.mean(sputter_yields):.3f}")
```

## Physics Background

### Binary Collision Approximation (BCA)

BCA is a method for simulating ion-solid interactions where:
- Ions interact with target atoms through binary collisions
- Energy transfer follows classical mechanics
- Electronic stopping is included phenomenologically

### Key Physical Processes

1. **Nuclear Stopping**: Direct collisions between ions and target nuclei
2. **Electronic Stopping**: Energy loss to target electrons
3. **Displacement Damage**: Creation of vacancies and interstitials
4. **Sputtering**: Ejection of target atoms from the surface

### Simulation Approach

- **Molecular Dynamics**: Full atomistic simulation of ion trajectories
- **Realistic Potentials**: Machine learning or empirical potentials
- **Thermalization**: System cooling between impacts
- **Statistical Analysis**: Multiple impacts for reliable statistics

## Troubleshooting

### Common Issues

1. **MACE not available**: Falls back to EMT calculator (less accurate but functional)
2. **Memory issues**: Reduce `n_ions` or `box_repeats`
3. **Long simulation times**: Reduce `nsteps` or use faster calculator
4. **No sputtering**: Increase ion energy or check sputter cutoff distance

### Performance Tips

- Use GPU if available (MACE supports CUDA)
- Reduce output frequency for faster simulations
- Use smaller systems for testing
- Consider using EMT calculator for quick tests

## Contributing

Feel free to contribute improvements:
- Add new materials and potentials
- Implement additional analysis features
- Optimize performance
- Add visualization tools

## References

- ASE Documentation: https://wiki.fysik.dtu.dk/ase/
- MACE Paper: [Machine Learning Atomic Cluster Expansion](https://arxiv.org/abs/2204.05249)
- BCA Theory: [Binary Collision Approximation](https://en.wikipedia.org/wiki/Binary_collision_approximation) 