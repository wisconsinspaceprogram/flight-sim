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

# Propellants
cea_fuel = 'Isopropanol'
cea_ox = 'LOX'

# Conversion factors
c_psiPa = 6894.76               # Conversion from psi to Pa

# Parameters
d_cc = 0.0762                   # Combustion chamber diameter, 3 in --> [m]
d_t = 1.66878 * 2 / 100         # Throat diameter [m]
d_e = 7.4781 / 100              # Exit diameter [m]
p_c = 500 * c_psiPa             # Chamber pressure 500 psi --> [Pa]
p_c_bar = p_c / 1e5             # Chamber pressure [bar]
p_e = 101325                    # Exit pressure, sea level --> [Pa]
p_amb = 101325                  # Ambient atmospheric pressure [Pa]
PcOvPe = p_c / p_e              # = 32.38 for 500 psi chamber, sea level exit
T_i = 298                       # Initial propellant temperature [K]
MR = 1.066                      # Mixture ratio [-]

A_cc = np.pi*(d_cc/2)**2        # Combustion chamber area [m^2]
A_t = np.pi*(d_t/2)**2          # Throat area [m^2]
A_e = np.pi*(d_e/2)**2          # Exit area [m^2]
cr = A_cc/A_t                   # Contraction ratio
eps = A_e/A_t                   # Expansion ratio (epsilon)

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

print(r"Results for Isopropanol-LOX 1000 lbf engine at Pc = %g psia, MR = %g, eps = %g"%(p_c/c_psiPa, MR, eps))
print("Isp (sec): ", IspVac)
print("Cstar (m/s): ", Cstar)
print("Tcomb (K): ", Tcomb)
print("Molecular Weight (kg/kmol): ", MW)
print("Gamma (throat): ", gamma_th)
print("Equivalence Ratio (r): ", ERr)
print("Equivalence Ratio (phi): ", ERphi)
print("Sonic Velocity (m/s) - exit: ", sonicVelocity_e)
print("Sonic Velocity (m/s) - throat: ", sonicVelocity_th)
print("Mach Number - exit: ", machNumber_e)
print("Velocity (m/s) - exit: ", v_e)
print("Velocity (m/s) - throat: ", v_th)
print("Density (kg/m^3) - exit: ", rho_e)
print("Density (kg/m^3) - throat: ", rho_th)
print("Mass flow rate (kg/s) - exit: ", m_dot_e)
print("Mass flow rate (kg/s) - throat: ", m_dot_th)
print("Thrust from v_e (N): ", F_t_ve)
print("Thrust from Cstar, CF (N): ", F_t_CstarCF)


# Plot chamber temperature vs mixture ratio at various chamber pressures
pcL = [750., 500., 250.]

comb_rxn = CEA_Obj(propName='', oxName=cea_ox, fuelName=cea_fuel)

plt.figure()

for Pc in pcL:
    tempArr = []
    MR = 0.5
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


# Plot ISP vs mixture ratio at various area ratios
Pc = 500

plt.figure()

for e in [5, 4, 3, 2, 1]:
    ispArr = []
    MR = 0.5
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
