import numpy as np
import matplotlib.pyplot as plt
from rocketcea.cea_obj import CEA_Obj
from rocketcea.cea_obj_w_units import CEA_Obj as CEA_Obj_w_units

#: RocketCEA wraps the NASA FORTRAN CEA code to calculate Isp, cstar, and Tcomb
#: This object wraps the English unit version of CEA_Obj to enable desired user units.
#: Same as CEA_Obj with standard units except, input and output units can be specified.
#:  parameter             default             options
#: isp_units            = 'sec',         # N-s/kg, m/s, km/s
#: cstar_units          = 'ft/sec',      # m/s
#: pressure_units       = 'psia',        # MPa, KPa, Pa, Bar, Atm, Torr
#: temperature_units    = 'degR',        # K, C, F
#: sonic_velocity_units = 'ft/sec',      # m/s
#: enthalpy_units       = 'BTU/lbm',     # J/g, kJ/kg, J/kg, kcal/kg, cal/g
#: density_units        = 'lbm/cuft',    # g/cc, sg, kg/m^3
#: specific_heat_units  = 'BTU/lbm degR' # kJ/kg-K, cal/g-C, J/kg-K (# note: cal/g K == BTU/lbm degR)
#: viscosity_units      = 'millipoise'   # lbf-sec/sqin, lbf-sec/sqft, lbm/ft-sec, poise, centipoise
#: thermal_cond_units   = 'mcal/cm-K-s'  # millical/cm-degK-sec, BTU/hr-ft-degF, BTU/s-in-degF, cal/s-cm-degC, W/cm-degC
#: fac_CR, Contraction Ratio of finite area combustor (None=infinite)
#: if make_debug_prints is True, print debugging info to terminal.

def throat_diameter(
    F,
    Pc,
    p_amb,
    cea_ox,
    cea_fuel,
    MR,
    cr,
    eps
):

    # CEA object
    cea = CEA_Obj_w_units(oxName=cea_ox, fuelName=cea_fuel, fac_CR=cr,
                        isp_units            = 'sec',
                        cstar_units          = 'm/sec',
                        pressure_units       = 'Pa',
                        temperature_units    = 'K',
                        sonic_velocity_units = 'm/sec',
                        enthalpy_units       = 'kJ/kg',
                        density_units        = 'kg/m^3',
                        specific_heat_units  = 'kJ/kg-K',
                        viscosity_units      = 'poise',
                        thermal_cond_units   = 'mcal/cm-K-s')

    # CEA performance
    CF = cea.get_PambCf(Pamb=p_amb,Pc=Pc, MR=MR, eps=eps)[0]

    # Throat area [m^2]
    At = F / (Pc * CF)

    # Throat diameter [m]
    dt = np.sqrt(4 * At / np.pi)

    return dt


# Propellants
cea_ox = 'LOX'
cea_fuel = 'Isopropanol'

# Conversion factors
c_psiPa = 6894.76               # Conversion from psi to Pa
c_inm = 0.0254                  # Conversion from inches to meters
c_lbfN = 4.44822                # Conversion from lbf to N

# Engine design parameters
F = 3000 * c_lbfN               # Thrust [N] (3000 lbf)
cr = 7                          # Contraction ratio
eps = 7                         # Expansion ratio (epsilon)
p_c = 500 * c_psiPa             # Chamber pressure 500 psi --> [Pa]
p_e = 101325                    # Exit pressure, sea level --> [Pa]
p_amb = 101325                  # Ambient atmospheric pressure [Pa]
MR = 1.066                      # Mixture ratio [-]

d_t = throat_diameter(F, p_c, p_amb, cea_ox, cea_fuel, MR, cr, eps)      # Throat diameter [m]
A_t = np.pi*(d_t/2)**2          # Throat area [m^2]
d_cc = 4 * c_inm                # Combustion chamber diameter, 4 in --> [m]
A_cc = np.pi*(d_cc/2)**2        # Combustion chamber area [m^2]
d_e = d_t * np.sqrt(eps)        # Exit diameter [m], for expansion ratio of 5
A_e = np.pi*(d_e/2)**2          # Exit area [m^2]

# CEA calculations
rocket = CEA_Obj_w_units(oxName=cea_ox, fuelName=cea_fuel, fac_CR=cr,
                        isp_units            = 'sec',
                        cstar_units          = 'm/sec',
                        pressure_units       = 'Pa',
                        temperature_units    = 'K',
                        sonic_velocity_units = 'm/sec',
                        enthalpy_units       = 'kJ/kg',
                        density_units        = 'kg/m^3',
                        specific_heat_units  = 'kJ/kg-K',
                        viscosity_units      = 'poise',
                        thermal_cond_units   = 'mcal/cm-K-s')

IspVac, Cstar, Tcomb, MW, gamma_th = rocket.get_IvacCstrTc_ThtMwGam(Pc=p_c, MR=MR, eps=eps)
ERr, ERphi = rocket.get_eqratio(Pc=p_c, MR=MR, eps=eps)
CF = rocket.get_PambCf(Pamb=p_amb,Pc=p_c, MR=MR, eps=eps)[0]

sonicVelocities = rocket.get_SonicVelocities(Pc=p_c, MR=MR, eps=eps, frozen=0, frozenAtThroat=0)
sonicVelocity_e = sonicVelocities[2]
sonicVelocity_th = sonicVelocities[1]

machNumber_e = rocket.get_MachNumber(Pc=p_c, MR=MR, eps=eps, frozen=0, frozenAtThroat=0)
v_e = machNumber_e * sonicVelocity_e
v_th = sonicVelocity_th

rho_e = rocket.get_Densities(Pc=p_c, MR=MR, eps=eps, frozen=0, frozenAtThroat=0)[2]
rho_th = rocket.get_Densities(Pc=p_c, MR=MR, eps=eps, frozen=0, frozenAtThroat=0)[1]

m_dot_e = rho_e * v_e * A_e
m_dot_th = rho_th * v_th * A_t      # diagnostic, should equal m_dot_e

F_t_ve = m_dot_e * v_e
F_t_CstarCF = m_dot_e * Cstar * CF

print(f"Results for {cea_fuel}-{cea_ox} {F/c_lbfN} lbf engine at Pc = {p_c/c_psiPa} psia, MR = {MR}, eps = {eps}")
print("Isp (sec): ", round(IspVac,1))
print("Cstar (m/s): ", round(Cstar))
print("Tcomb (K): ", round(Tcomb))
print("Molecular Weight (kg/kmol): ", round(MW,2))
print("Gamma (throat): ", round(gamma_th,3))
print("Equivalence Ratio (r): ", round(ERr,3))
print("Equivalence Ratio (phi): ", round(ERphi,3))
print("Sonic Velocity (m/s) - exit: ", round(sonicVelocity_e))
print("Sonic Velocity (m/s) - throat: ", round(sonicVelocity_th))
print("Mach Number - exit: ", round(machNumber_e,3))
print("Velocity (m/s) - exit: ", round(v_e))
print("Velocity (m/s) - throat: ", round(v_th))
print("Density (kg/m^3) - exit: ", round(rho_e,4))
print("Density (kg/m^3) - throat: ", round(rho_th,3))
print("Mass flow rate (kg/s) - exit: ", round(m_dot_e,3))
print("Mass flow rate (kg/s) - throat: ", round(m_dot_th,3))
print("Thrust from v_e (N): ", round(round(F_t_ve,-1)))
print("Thrust from Cstar, CF (N): ", round(round(F_t_CstarCF,-1)))
print("Throat Diameter (cm):", round(d_t*100,4))

d_p = 0.5 * c_inm
A_p = np.pi*(d_p/2)**2
rho_fuel = 780
rho_ox = 1152
rho = rho_fuel
m_dot_max = A_p * np.sqrt(2 * p_c * rho)
v_fluid = m_dot_e / (rho * A_p)
print(f"For pipe diameter {d_p / c_inm} in, we have maximum fluid velocity {round(v_fluid,2)} m/s")

# -----------------------------------------
# Diagnostic plots
# -----------------------------------------

comb_rxn = CEA_Obj(propName='', oxName=cea_ox, fuelName=cea_fuel)

# Chamber temperature vs mixture ratio at various chamber pressures (eps = 5)
pcL = [750, 500, 250]

plt.figure()

for Pc in pcL:
    MR = 0.5
    tempArr = []
    mrArr = []
    while MR < 4.0:
        tempArr.append((5/9)*comb_rxn.get_Temperatures(Pc=Pc, MR=MR, eps=5)[1])            # Convert degR to K
        mrArr.append(MR)
        MR += 0.05
    plt.plot(mrArr, tempArr, label='Pc=%g psia'%Pc)

plt.axhline(1700, color = 'red')                # Line for melting point of stainless steel
plt.legend(loc='best')
plt.grid(True)
plt.title(comb_rxn.desc)
plt.xlabel('Mixture Ratio')
plt.ylabel('Chamber temperature (K)')
plt.show()

# ISP vs mixture ratio at various area ratios (Pc = 500 psia)
Pc = 500

plt.figure()

for e in np.linspace(1, eps, np.ceil(eps))[::-1]:
    MR = 0.5
    ispArr = []
    mrArr = []
    while MR < 4.0:
        ispArr.append(comb_rxn(Pc, MR, e))
        mrArr.append(MR)
        MR += 0.02
    plt.plot(mrArr, ispArr, label='A_e/A_t = %g'%e)

plt.legend(loc='best')
plt.grid(True)
plt.title(comb_rxn.desc)
plt.xlabel('Mixture Ratio')
plt.ylabel('Isp ODE (sec)')
plt.show()
