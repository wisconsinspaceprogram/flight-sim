import numpy as np
from scipy.optimize import least_squares
from rocketcea.cea_obj_w_units import CEA_Obj as CEA_Obj_w_units

# ============================================================
# Constants
# ============================================================

c_psiPa = 6894.76
c_inm = 0.0254
c_lbfN = 4.44822

# ============================================================
# Helpers
# ============================================================

def scalar(x):
    return float(np.atleast_1d(x)[0])

def convertTemp(from_unit, to_unit, T):
    if from_unit == 'F' and to_unit == 'K':
        return (T - 32) * 5/9 + 273.15
    elif from_unit == 'C' and to_unit == 'K':
        return T + 273.15
    else:
        raise ValueError("Conversion not implemented")

def ipa_density(T):
    return 924.14 + 0.0787*T - 0.0017*T**2

def refpropm(prop, T, P, fluid):
    if fluid.lower() == 'oxygen':
        return 1141.0
    return 1000.0

def incompressible_mdot(cdA, rho, P_up, P_down):
    dP = P_up - P_down
    if dP <= 0:
        return 0.0
    return cdA * np.sqrt(2.0 * rho * dP)

# ============================================================
# RocketCEA Setup
# ============================================================

rocket = CEA_Obj_w_units(
    oxName='LOX',
    fuelName='Isopropanol',
    fac_CR=2.5,
    isp_units='sec',
    cstar_units='m/sec',
    pressure_units='Pa',
    temperature_units='K',
    sonic_velocity_units='m/sec',
    enthalpy_units='kJ/kg',
    density_units='kg/m^3',
    specific_heat_units='kJ/kg-K',
    viscosity_units='poise',
    thermal_cond_units='mcal/cm-K-s'
)

def run_cea(Pc, MR, eps):
    Pc = scalar(Pc)
    MR = max(scalar(MR), 1e-6)

    _, C_star, _, _, _ = rocket.get_IvacCstrTc_ThtMwGam(
        Pc=Pc, MR=MR, eps=eps
    )

    CF = rocket.get_PambCf(
        Pamb=101325,
        Pc=Pc,
        MR=MR,
        eps=eps
    )[0]

    return scalar(C_star), scalar(CF)

# ============================================================
# System Residual (3 Equations, 3 Unknowns)
# ============================================================

def system_residual(x,
                    P_ox_tank, P_fu_tank,
                    T_ox_man, T_fu_man,
                    A_t,
                    cdA_ox_vent, cdA_fu_vent,
                    cdA_ox_inj, cdA_fu_inj, cdA_film_inj,
                    AreaRatio, eta_Cstar):

    Pc, P_ox_man, P_fu_man = x

    rho_ox = refpropm('D', T_ox_man, 0, 'oxygen')
    rho_fu = ipa_density(T_fu_man)

    # --- Venturi flows ---
    mdot_ox_vent = incompressible_mdot(cdA_ox_vent, rho_ox,
                                       P_ox_tank, P_ox_man)

    mdot_fu_vent = incompressible_mdot(cdA_fu_vent, rho_fu,
                                       P_fu_tank, P_fu_man)

    # --- Injector flows ---
    mdot_ox_inj = incompressible_mdot(cdA_ox_inj, rho_ox,
                                      P_ox_man, Pc)

    mdot_fu_inj = incompressible_mdot(cdA_fu_inj, rho_fu,
                                      P_fu_man, Pc)

    mdot_film = incompressible_mdot(cdA_film_inj, rho_fu,
                                    P_fu_man, Pc)

    # Residual 1: Ox continuity
    r1 = mdot_ox_vent - mdot_ox_inj

    # Residual 2: Fuel continuity
    r2 = mdot_fu_vent - (mdot_fu_inj + mdot_film)

    # Residual 3: Chamber pressure
    if mdot_fu_inj <= 0:
        MR = 1.0
    else:
        MR = mdot_ox_inj / mdot_fu_inj

    mdot_tot = mdot_ox_inj + mdot_fu_inj + mdot_film

    C_star, _ = run_cea(Pc, MR, AreaRatio)
    Pc_calc = eta_Cstar * C_star * mdot_tot / A_t

    r3 = Pc_calc - Pc

    mdot_scale = max(mdot_tot, 1e-3)
    pressure_scale = max(Pc, 1e5)

    return [
        r1 / mdot_scale,
        r2 / mdot_scale,
        r3 / pressure_scale
]

# ============================================================
# Main Script
# ============================================================

# Geometry
d_t = 1.315 * c_inm
d_fu_inj = 1.85e-3
d_ox_inj = 1.7e-3
d_film_inj = 0.51e-3
d_ox_vent = 9/32 * c_inm
d_fu_vent = 5/16 * c_inm

N_inj = 24
N_film_inj = 42
cd_inj = 0.6
cd_vent = 0.98
AreaRatio = 5
eta_Cstar = 0.9

A_t = np.pi/4 * d_t**2

cdA_ox_inj = N_inj * cd_inj * np.pi/4 * d_ox_inj**2
cdA_fu_inj = N_inj * cd_inj * np.pi/4 * d_fu_inj**2
cdA_film_inj = N_film_inj * cd_inj * np.pi/4 * d_film_inj**2

cdA_ox_vent = cd_vent * np.pi/4 * d_ox_vent**2
cdA_fu_vent = cd_vent * np.pi/4 * d_fu_vent**2

# Tank Conditions
P_ox_tank = 600 * c_psiPa
P_fu_tank = 600 * c_psiPa
T_ox_man = 70
T_fu_man = convertTemp('F', 'K', 40)

# ============================================================
# Solve
# ============================================================

x0 = [
    P_ox_tank * 0.8,  # Pc
    P_ox_tank * 0.9,  # P_ox_man
    P_fu_tank * 0.9   # P_fu_man
]

lower_bounds = [
    1e5,
    1e5,
    1e5
]

upper_bounds = [
    min(P_ox_tank, P_fu_tank) * 0.99,
    P_ox_tank * 0.999,
    P_fu_tank * 0.999
]

solution = least_squares(
    system_residual,
    x0,
    bounds=(lower_bounds, upper_bounds),
    args=(P_ox_tank, P_fu_tank,
          T_ox_man, T_fu_man,
          A_t,
          cdA_ox_vent, cdA_fu_vent,
          cdA_ox_inj, cdA_fu_inj, cdA_film_inj,
          AreaRatio, eta_Cstar),
    xtol=1e-8,
    ftol=1e-8,
    verbose=0
)

Pc, P_ox_man, P_fu_man = solution.x

# ============================================================
# Post-Processing
# ============================================================

rho_ox = refpropm('D', T_ox_man, 0, 'oxygen')
rho_fu = ipa_density(T_fu_man)

mdot_ox = incompressible_mdot(cdA_ox_inj, rho_ox, P_ox_man, Pc)
mdot_fu = incompressible_mdot(cdA_fu_inj, rho_fu, P_fu_man, Pc)
mdot_film = incompressible_mdot(cdA_film_inj, rho_fu, P_fu_man, Pc)

MR = mdot_ox / mdot_fu
mdot_tot = mdot_ox + mdot_fu + mdot_film

_, CF = run_cea(Pc, MR, AreaRatio)
Thrust = CF * Pc * A_t

# Unit conversions
Pc_psi = Pc / c_psiPa
P_ox_man_psi = P_ox_man / c_psiPa
P_fu_man_psi = P_fu_man / c_psiPa
Thrust_lbf = Thrust / c_lbfN

# ============================================================
# Output
# ============================================================

print("\n" + "="*60)
print("ENGINE PERFORMANCE (LEAST_SQUARES SOLVER)".center(60))
print("="*60)

print(f"{'Solver Converged:':30} {solution.success}")
print(f"{'Residual Norm:':30} {np.linalg.norm(solution.fun):12.3e}")

print("-"*60)

print(f"{'Thrust:':30} {Thrust_lbf:12.3f} lbf")
print(f"{'Chamber Pressure:':30} {Pc_psi:12.3f} psia")
print(f"{'Mixture Ratio (O/F):':30} {MR:12.3f}")

print("-"*60)

print(f"{'Ox Manifold Pressure:':30} {P_ox_man_psi:12.3f} psia")
print(f"{'Fuel Manifold Pressure:':30} {P_fu_man_psi:12.3f} psia")

print("-"*60)

print(f"{'Oxidizer Mass Flow:':30} {mdot_ox:12.4f} kg/s")
print(f"{'Fuel Mass Flow:':30} {mdot_fu:12.4f} kg/s")
print(f"{'Film Cooling Flow:':30} {mdot_film:12.4f} kg/s")

print("-"*60)

print(f"{'Total Mass Flow:':30} {mdot_tot:12.4f} kg/s")

print("="*60 + "\n")
