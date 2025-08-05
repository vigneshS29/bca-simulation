#!/usr/bin/env python3
"""
Simple example of BCA simulation usage
"""

from bca_main import run_bca_simulation
from bca_config import get_preset_config

def main():
    print("Running simple BCA simulation example...")
    
    # Use hydrogen implantation preset
    config = get_preset_config('hydrogen_implantation')
    
    # Modify for faster testing
    config['n_ions'] = 3  # Fewer ions for quick test
    config['nsteps'] = 1000  # Fewer steps for quick test
    
    print("Configuration:")
    print(f"  Ions: {config['n_ions']} {config['ion_symbol']} atoms")
    print(f"  Target: {config['target_symbol']}")
    print(f"  Energy: {config['ion_energy_eV']} eV")
    print(f"  Steps per impact: {config['nsteps']}")
    
    # Run simulation
    results = run_bca_simulation(config)
    
    if results:
        print(f"\nSimulation completed!")
        print(f"Total sputtered: {results['total_sputtered']}")
        print(f"Total displaced: {results['total_displaced']}")
        print(f"Average sputter yield: {results['total_sputtered']/config['n_ions']:.3f} atoms/ion")

if __name__ == "__main__":
    main() 