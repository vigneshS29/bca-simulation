#!/usr/bin/env python3
"""
Example script demonstrating BCA simulation usage
"""

import numpy as np
import matplotlib.pyplot as plt
from bca_main import run_bca_simulation
from bca_config import get_preset_config, print_config_summary

def run_example_simulations():
    """Run a few example BCA simulations."""
    
    print("="*60)
    print("BCA SIMULATION EXAMPLES")
    print("="*60)
    
    # Example 1: Hydrogen implantation in silicon
    print("\n1. Hydrogen implantation in silicon (normal incidence)")
    config1 = get_preset_config('hydrogen_implantation')
    print_config_summary(config1)
    
    results1 = run_bca_simulation(config1)
    
    if results1:
        print(f"Results: {results1['total_sputtered']} sputtered, {results1['total_displaced']} displaced atoms")
    
    # Example 2: Helium sputtering of carbon (oblique incidence)
    print("\n2. Helium sputtering of carbon (oblique incidence)")
    config2 = get_preset_config('helium_sputtering')
    print_config_summary(config2)
    
    results2 = run_bca_simulation(config2)
    
    if results2:
        print(f"Results: {results2['total_sputtered']} sputtered, {results2['total_displaced']} displaced atoms")
    
    # Example 3: Custom configuration
    print("\n3. Custom configuration: Argon on Iron")
    config3 = {
        'n_ions': 5,
        'ion_symbol': 'Ar',
        'target_symbol': 'Fe',
        'ion_energy_eV': 3000.0,
        'impact_parameter': 5.0,
        'beam_theta_deg': 20.0,
        'beam_phi_deg': 0.0,
        'box_repeats': (4, 4, 2),
        'vacuum': 8.0,
        'timestep': 1.0,
        'nsteps': 1500,
        'displacement_threshold': 1.5,
        'z_sputter_cutoff': 5.0,
        'output_interval': 100,
        'sequential_impacts': True,
        'cooling_steps': 300,
        'temperature': 300,
    }
    
    print_config_summary(config3)
    results3 = run_bca_simulation(config3)
    
    if results3:
        print(f"Results: {results3['total_sputtered']} sputtered, {results3['total_displaced']} displaced atoms")

def analyze_results():
    """Analyze saved results from previous simulations."""
    
    print("\n" + "="*60)
    print("ANALYZING SAVED RESULTS")
    print("="*60)
    
    try:
        # Load results
        data = np.load('bca_results.npz', allow_pickle=True)
        
        print("Available data:")
        for key in data.keys():
            print(f"  - {key}")
        
        if 'impact_results' in data:
            impact_results = data['impact_results']
            print(f"\nNumber of impacts analyzed: {len(impact_results)}")
            
            # Extract statistics
            sputter_yields = [r['sputtered_count'] for r in impact_results]
            displacement_yields = [r['displaced_count'] for r in impact_results]
            energy_depositions = [r['energy_deposited'] for r in impact_results]
            
            print(f"\nSputter yield statistics:")
            print(f"  Mean: {np.mean(sputter_yields):.3f} atoms/ion")
            print(f"  Std:  {np.std(sputter_yields):.3f} atoms/ion")
            print(f"  Min:  {np.min(sputter_yields)} atoms/ion")
            print(f"  Max:  {np.max(sputter_yields)} atoms/ion")
            
            print(f"\nDisplacement yield statistics:")
            print(f"  Mean: {np.mean(displacement_yields):.3f} atoms/ion")
            print(f"  Std:  {np.std(displacement_yields):.3f} atoms/ion")
            print(f"  Min:  {np.min(displacement_yields)} atoms/ion")
            print(f"  Max:  {np.max(displacement_yields)} atoms/ion")
            
            print(f"\nEnergy deposition statistics:")
            print(f"  Mean: {np.mean(energy_depositions):.3f} eV")
            print(f"  Std:  {np.std(energy_depositions):.3f} eV")
            print(f"  Min:  {np.min(energy_depositions):.3f} eV")
            print(f"  Max:  {np.max(energy_depositions):.3f} eV")
            
            # Plot impact-by-impact results
            plt.figure(figsize=(12, 8))
            
            plt.subplot(2, 2, 1)
            plt.plot(sputter_yields, 'bo-')
            plt.xlabel('Impact Number')
            plt.ylabel('Sputter Yield (atoms/ion)')
            plt.title('Sputter Yield vs Impact')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 2, 2)
            plt.plot(displacement_yields, 'ro-')
            plt.xlabel('Impact Number')
            plt.ylabel('Displacement Yield (atoms/ion)')
            plt.title('Displacement Yield vs Impact')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 2, 3)
            plt.plot(energy_depositions, 'go-')
            plt.xlabel('Impact Number')
            plt.ylabel('Energy Deposited (eV)')
            plt.title('Energy Deposition vs Impact')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 2, 4)
            plt.hist(sputter_yields, bins=10, alpha=0.7, color='blue')
            plt.xlabel('Sputter Yield (atoms/ion)')
            plt.ylabel('Frequency')
            plt.title('Sputter Yield Distribution')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('impact_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"\nImpact analysis plot saved to 'impact_analysis.png'")
        
        if 'damage_profile' in data and 'z_centers' in data:
            damage_profile = data['damage_profile']
            z_centers = data['z_centers']
            
            plt.figure(figsize=(10, 6))
            plt.plot(z_centers, damage_profile, 'b-', linewidth=2)
            plt.xlabel('Depth (Å)')
            plt.ylabel('Cumulative Displacement (Å)')
            plt.title('Damage Depth Profile')
            plt.grid(True, alpha=0.3)
            plt.savefig('damage_profile_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Damage profile analysis saved to 'damage_profile_analysis.png'")
            
    except FileNotFoundError:
        print("No saved results found. Run simulations first.")
    except Exception as e:
        print(f"Error loading results: {e}")

def compare_materials():
    """Compare different target materials with same ion beam."""
    
    print("\n" + "="*60)
    print("COMPARING DIFFERENT TARGET MATERIALS")
    print("="*60)
    
    # Base configuration
    base_config = {
        'n_ions': 8,
        'ion_symbol': 'Ar',
        'ion_energy_eV': 2000.0,
        'beam_theta_deg': 0.0,  # Normal incidence
        'beam_phi_deg': 0.0,
        'box_repeats': (4, 4, 2),
        'vacuum': 8.0,
        'timestep': 1.0,
        'nsteps': 2000,
        'displacement_threshold': 1.5,
        'z_sputter_cutoff': 5.0,
        'output_interval': 100,
        'sequential_impacts': True,
        'cooling_steps': 300,
        'temperature': 300,
    }
    
    materials = ['C', 'Si', 'Fe']
    results_comparison = {}
    
    for material in materials:
        print(f"\nSimulating Ar → {material}")
        config = base_config.copy()
        config['target_symbol'] = material
        
        results = run_bca_simulation(config)
        
        if results:
            results_comparison[material] = {
                'sputter_yield': results['total_sputtered'] / config['n_ions'],
                'displacement_yield': results['total_displaced'] / config['n_ions']
            }
    
    # Plot comparison
    if results_comparison:
        materials_list = list(results_comparison.keys())
        sputter_yields = [results_comparison[m]['sputter_yield'] for m in materials_list]
        displacement_yields = [results_comparison[m]['displacement_yield'] for m in materials_list]
        
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.bar(materials_list, sputter_yields, color='blue', alpha=0.7)
        plt.xlabel('Target Material')
        plt.ylabel('Sputter Yield (atoms/ion)')
        plt.title('Sputter Yield Comparison')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.bar(materials_list, displacement_yields, color='red', alpha=0.7)
        plt.xlabel('Target Material')
        plt.ylabel('Displacement Yield (atoms/ion)')
        plt.title('Displacement Yield Comparison')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('material_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nMaterial comparison plot saved to 'material_comparison.png'")
        
        # Print summary
        print(f"\nComparison Summary:")
        for material in materials_list:
            print(f"{material}: Sputter={sputter_yields[materials_list.index(material)]:.3f}, "
                  f"Displacement={displacement_yields[materials_list.index(material)]:.3f}")

if __name__ == "__main__":
    print("BCA Simulation Examples")
    print("Choose an option:")
    print("1. Run example simulations")
    print("2. Analyze saved results")
    print("3. Compare different materials")
    print("4. Run all examples")
    
    choice = input("Enter your choice (1-4): ").strip()
    
    if choice == '1':
        run_example_simulations()
    elif choice == '2':
        analyze_results()
    elif choice == '3':
        compare_materials()
    elif choice == '4':
        run_example_simulations()
        analyze_results()
        compare_materials()
    else:
        print("Invalid choice. Running all examples...")
        run_example_simulations()
        analyze_results()
        compare_materials()
    
    print("\nExamples completed!") 