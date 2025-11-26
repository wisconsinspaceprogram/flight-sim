"""
Main Flight Calculator

Flight model for a vertical rocket launch including:
- ISA atmosphere
- Mach-dependent drag coefficient
- Mass variation during burn, thrust, drag, and gravity

Run as a script to simulate and plot altitude/velocity.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Conversion factors
# ---------------------------------------------------------------------------
c_lbfN = 4.44822162     # N per lbf
c_lbmkg = 0.45359237    # kg per lbm

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
g_e = 9.80665           # m/s^2, standard gravity
gamma_air = 1.4         # ratio of specific heats
R_air = 287.05          # J/(kg*K)
P_a0 = 101325.0         # Pa, sea level standard pressure
T0 = 288.15             # K, sea level standard temperature

# ---------------------------------------------------------------------------
# Flight / vehicle parameters
# ---------------------------------------------------------------------------
t_b = 15                             # burn time [s]
m_dot_LOX = 1.067                   # propellant LOX flow [kg/s]
m_dot_IPA = 1.067                   # propellant IPA flow [kg/s]
m_dot = m_dot_LOX + m_dot_IPA

# geometry
A_cross = np.pi * (0.2032 / 2.0) ** 2   # m^2 (0.2032 m = 8 in)

# thrust
J_lbf = 1100.0               # lbf (original)
J = J_lbf * c_lbfN           # N

# masses
m_dry_lbm = 60.0
m_dry = m_dry_lbm * c_lbmkg  # kg
m_prop = m_dot * t_b         # kg
m_wet = m_dry + m_prop       # kg

# derived engine/mass quantities
u_e = J / m_dot              # effective exhaust velocity (m/s)
R = m_wet / m_dry            # mass ratio

# ---------------------------------------------------------------------------
# Aerodynamic and atmosphere models
# ---------------------------------------------------------------------------
def drag_coefficient(M):
    """Smooth Mach-dependent drag coefficient model.

    This function returns a continuous approximation of Cd(M) with a
    baseline subsonic value, a Gaussian-like transonic spike near Mach 1,
    and a gentle return toward the baseline at higher Mach numbers.

    The coefficients are empirical/fitting parameters chosen for a
    slender amateur rocket; they can be tuned to match wind-tunnel or CFD
    data for a specific vehicle.
    """
    M = float(M)
    if M <= 0.0:
        return 0.0

    # baseline subsonic Cd
    Cd0 = 0.6

    # transonic spike: amplitude and width
    amp = 0.6
    width = 0.07
    bump = amp * np.exp(-0.5 * ((M - 1.0) / width) ** 2)

    # gradual supersonic adjustment (small reduction beyond ~1.2)
    sup_adjust = 0.25 / (1.0 + np.exp((M - 1.2) / 0.15))

    Cd = Cd0 + bump - sup_adjust
    # enforce reasonable bounds
    Cd = max(0.05, min(Cd, 3.0))
    return Cd


def air_conditions(h):
    """Return temperature (K), pressure (Pa), density (kg/m^3) at altitude h (m).

    Implements a layered ISA model up to 100 km using standard layer bases and
    lapse rates. For altitudes above the highest defined layer the function
    uses an exponential (isothermal) approximation.
    """
    # Standard layer base heights (m) and lapse rates (K/m) per ISA/ICAO
    bases = [0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0]
    lapse_rates = [-0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020]

    # ensure non-negative altitude for lookup
    h = max(h, 0.0)

    # initialize base conditions
    T_base = T0
    P_base = P_a0
    h_base = 0.0

    for i, L in enumerate(lapse_rates):
        h_top = bases[i+1]
        # if altitude is within this layer
        if h <= h_top:
            if L == 0.0:
                T = T_base
                P = P_base * np.exp(-g_e * (h - h_base) / (R_air * T_base))
            else:
                T = T_base + L * (h - h_base)
                P = P_base * (T / T_base) ** (-g_e / (L * R_air))
            rho = P / (R_air * T)
            return T, P, rho

        # otherwise compute conditions at the top of this layer and continue
        if L == 0.0:
            T_top = T_base
            P_top = P_base * np.exp(-g_e * (h_top - h_base) / (R_air * T_base))
        else:
            T_top = T_base + L * (h_top - h_base)
            P_top = P_base * (T_top / T_base) ** (-g_e / (L * R_air))

        # advance to next layer
        h_base = h_top
        T_base = T_top
        P_base = P_top

    # altitude is above last defined base (>= 84852 m). Approximate as isothermal
    # using last computed base temperature
    T = T_base
    P = P_base * np.exp(-g_e * (h - h_base) / (R_air * T))
    rho = P / (R_air * T)
    return T, P, rho


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------
def altitude_velocity_derivatives(t, y):
    """Return [dh/dt, dv/dt] for state y = [h, v]."""
    h, v = y
    # protect against negative altitudes in atmosphere model
    h_for_atm = max(h, 0.0)
    T_air, _, rho_air = air_conditions(h_for_atm)
    a_air = np.sqrt(gamma_air * R_air * T_air)
    M = abs(v) / a_air if a_air > 0 else 0.0
    C_d = drag_coefficient(M)

    # drag force: 0.5 * rho * Cd * A * v * |v| (opposes motion)
    drag_force = -0.5 * rho_air * C_d * A_cross * v * abs(v)

    # mass variation during burn (m_dot in kg/s)
    m = m_wet - m_dot * min(t, t_b)

    # thrust (assumed upward +)
    thrust = J if t <= t_b else 0.0

    dvdt = (thrust + drag_force) / m - g_e
    dhdt = v
    return [dhdt, dvdt]


def altitude_velocity_derivatives_no_drag(t, y):
    """Dynamics with zero aerodynamic drag for comparison/testing."""
    h, v = y
    # mass variation during burn
    m = m_wet - m_dot * min(t, t_b)
    thrust = J if t <= t_b else 0.0
    dvdt = thrust / m - g_e
    dhdt = v
    return [dhdt, dvdt]


def analytical_apogee_no_drag():
    """Analytical estimate for apogee in vacuum (no drag), accounting for finite burn.

    Uses the closed-form expression that arises from integrating the
    variable-mass equation with constant thrust and linear mass loss.
    This formula matches the expression printed in the original script
    for quick comparison.
    """
    # avoid division by zero if no propellant
    if m_wet <= m_dry or m_dot <= 0:
        return 0.0
    try:
        term1 = (u_e * np.log(R))**2 / (2.0 * g_e)
        term2 = u_e * t_b * (R * np.log(R) / (R - 1.0) - 1.0)
        return term1 - term2
    except Exception:
        return np.nan


def ground_event(t, y):
    # event to stop integration when altitude returns to zero (descending)
    return y[0]


ground_event.terminal = True
ground_event.direction = -1


def rocket_flight_simulation(t_max=200.0):
    h0 = 0.0
    v0 = 0.0
    y0 = [h0, v0]
    t_span = (0.0, t_max)

    sol = solve_ivp(altitude_velocity_derivatives, t_span, y0,
                    dense_output=True, max_step=0.1, events=ground_event)
    return sol


def apogee_for_burn_time(burn_time, t_max=300.0):
    """Run numerical simulation (with drag) for a given burn time and return apogee.

    This function temporarily updates global variables that depend on burn time
    (m_prop, m_wet, R, t_b) and runs the normal `rocket_flight_simulation`.
    """
    global t_b, m_prop, m_wet, R, u_e

    # save old values
    t_b_old = t_b
    m_prop_old = m_prop
    m_wet_old = m_wet
    R_old = R
    u_e_old = u_e

    try:
        t_b = float(burn_time)
        m_prop = m_dot * t_b
        m_wet = m_dry + m_prop
        R = m_wet / m_dry
        u_e = J / m_dot

        sol = rocket_flight_simulation(t_max=t_max)
        h_vals = sol.y[0]
        if h_vals.size == 0:
            return 0.0
        return float(np.max(h_vals))
    finally:
        # restore globals
        t_b = t_b_old
        m_prop = m_prop_old
        m_wet = m_wet_old
        R = R_old
        u_e = u_e_old


if __name__ == '__main__':
    # Run simulation
    # numerical with drag
    sol = rocket_flight_simulation()
    t_vals = sol.t
    h_vals = sol.y[0]
    v_vals = sol.y[1]

    # numerical without drag
    sol_no_drag = solve_ivp(altitude_velocity_derivatives_no_drag, (0.0, 200.0), [0.0, 0.0],
                             dense_output=True, max_step=0.1, events=ground_event)
    t_nd = sol_no_drag.t
    h_nd = sol_no_drag.y[0]
    v_nd = sol_no_drag.y[1]

    # compute apogees
    idx_apogee = np.argmax(h_vals)
    t_apogee = t_vals[idx_apogee]
    h_apogee = h_vals[idx_apogee]

    idx_apogee_nd = np.argmax(h_nd)
    t_apogee_nd = t_nd[idx_apogee_nd]
    h_apogee_nd = h_nd[idx_apogee_nd]

    # analytical no-drag apogee
    h_analytical = analytical_apogee_no_drag()

    print(f"Numerical (with drag)   apogee: {h_apogee:.1f} m at t = {t_apogee:.2f} s")
    print(f"Numerical (no drag)     apogee: {h_apogee_nd:.1f} m at t = {t_apogee_nd:.2f} s")
    print(f"Analytical (no drag)    apogee: {h_analytical:.1f} m (formula)")
    if sol.t_events[0].size > 0:
        print(f"Landed (or returned to ground) at t = {sol.t_events[0][0]:.2f} s")

    # Plot comparison
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t_vals, h_vals / 1000.0, label='With drag')
    plt.plot(t_nd, h_nd / 1000.0, '--', label='No drag (numerical)')
    plt.ylabel('Altitude (km)')
    plt.grid(True)
    plt.title('Rocket Flight Simulation: Drag vs No Drag')
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(t_vals, v_vals, label='With drag')
    plt.plot(t_nd, v_nd, '--', label='No drag (numerical)')
    plt.ylabel('Velocity (m/s)')
    plt.xlabel('Time (s)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

    # Apogee vs burn time (with drag)
    tb_values = np.linspace(5, 20.0, 31)
    apogees = []
    print('\nComputing apogee vs burn time (this may take a moment)...')
    for tb in tb_values:
        h_max = apogee_for_burn_time(tb, t_max=300.0)
        apogees.append(h_max)

    plt.figure(figsize=(8, 4))
    plt.plot(tb_values, np.array(apogees) / 1000.0, '-o')
    plt.xlabel('Burn time (s)')
    plt.ylabel('Apogee (km)')
    plt.title('Apogee vs Burn Time (with drag)')
    plt.grid(True)
    # save results to file for later inspection
    try:
        np.savetxt('apogee_vs_burn.csv', np.column_stack((tb_values, np.array(apogees))),
                   header='t_b_s,apogee_m', delimiter=',', comments='')
        plt.savefig('apogee_vs_burn.png', dpi=200)
        print("Saved apogee_vs_burn.png and apogee_vs_burn.csv in current directory.")
    except Exception as e:
        print('Warning: could not save apogee vs burn outputs:', e)
    plt.show()


# # Diagnostic: Cd vs Mach
# M_range = np.linspace(0.0, 3.0, 301)
# Cd_vals = [drag_coefficient(M) for M in M_range]
# print('\nCd vs Mach samples:')
# for M_check in [0.2, 0.5, 0.8, 1.0, 1.2, 2.0]:
#     print(f'  Mach {M_check:.1f}: Cd = {drag_coefficient(M_check):.3f}')

# plt.figure(figsize=(8, 4))
# plt.plot(M_range, Cd_vals, '-k')
# plt.xlabel('Mach number')
# plt.ylabel('Drag coefficient Cd')
# plt.title('Drag coefficient vs Mach (model)')
# plt.grid(True)
# plt.ylim(0, max(1.5, max(Cd_vals) * 1.1))
# plt.show()

# def simulate_apogee_for_total_prop(M_prop_total, t_b_current, u_e0, t_max=300.0):
#     """Simulate trajectory (with drag) for a given total prop mass and burn time.

#     Assumes constant exhaust velocity `u_e0` and computes thrust = m_dot * u_e0
#     with m_dot = M_prop_total / t_b_current. Returns (apogee_m, solution).
#     """
#     m_dot_curr = M_prop_total / float(t_b_current)
#     m_wet_curr = m_dry + M_prop_total

#     def deriv(t, y):
#         h, v = y
#         h_for_atm = max(h, 0.0)
#         T_air, _, rho_air = air_conditions(h_for_atm)
#         a_air = np.sqrt(gamma_air * R_air * T_air)
#         M = abs(v) / a_air if a_air > 0 else 0.0
#         C_d = drag_coefficient(M)
#         drag_force = -0.5 * rho_air * C_d * A_cross * v * abs(v)

#         m = m_wet_curr - m_dot_curr * min(t, t_b_current)
#         thrust = m_dot_curr * u_e0 if t <= t_b_current else 0.0

#         dvdt = (thrust + drag_force) / m - g_e
#         dhdt = v
#         return [dhdt, dvdt]

#     # use tighter tolerances and smaller max step to reduce numerical noise
#     sol = solve_ivp(deriv, (0.0, t_max), [0.0, 0.0], dense_output=True,
#                     rtol=1e-8, atol=1e-8, max_step=0.05, events=ground_event)

#     # determine end time (event or solver end)
#     if sol.t_events and len(sol.t_events) > 0 and sol.t_events[0].size > 0:
#         t_end = float(sol.t_events[0][0])
#     else:
#         t_end = float(sol.t[-1])

#     # sample dense solution on a fine uniform grid to compute a smooth apogee
#     t_sample = np.linspace(0.0, t_end, max(2000, int(np.ceil( (t_end/0.02) ))))
#     y_sample = sol.sol(t_sample)
#     h_sample = y_sample[0]
#     return float(np.max(h_sample)), sol


# def optimize_burn_time_for_total_prop(M_prop_total, u_e0, tb_min=0.5, tb_max=60.0,
#                                       coarse_N=40, refine_N=200, t_max=300.0):
#     """Find burn time that maximizes apogee for fixed total propellant mass.

#     Uses a two-stage search: coarse grid then local refinement.
#     Returns a dict with optimal burn time, corresponding m_dot, apogee, and solution.
#     """
#     tb_coarse = np.linspace(tb_min, tb_max, coarse_N)
#     apogees = []
#     for tb in tb_coarse:
#         hmax, _ = simulate_apogee_for_total_prop(M_prop_total, tb, u_e0, t_max=t_max)
#         apogees.append(hmax)
#     apogees = np.array(apogees)
#     i_best = int(np.nanargmax(apogees))
#     tb_best_coarse = tb_coarse[i_best]

#     # refine around best coarse value
#     half_width = max((tb_max - tb_min) / coarse_N * 1.5, 0.1)
#     tb_lo = max(tb_min, tb_best_coarse - half_width)
#     tb_hi = min(tb_max, tb_best_coarse + half_width)
#     tb_refine = np.linspace(tb_lo, tb_hi, refine_N)
#     apogees_ref = []
#     sols = []
#     for tb in tb_refine:
#         hmax, sol = simulate_apogee_for_total_prop(M_prop_total, tb, u_e0, t_max=t_max)
#         apogees_ref.append(hmax)
#         sols.append(sol)
#     apogees_ref = np.array(apogees_ref)
#     i_best_ref = int(np.nanargmax(apogees_ref))
#     tb_best = float(tb_refine[i_best_ref])
#     h_best = float(apogees_ref[i_best_ref])
#     m_dot_best = M_prop_total / tb_best
#     sol_best = sols[i_best_ref]

#     return {
#         't_b_opt': tb_best,
#         'm_dot_opt': m_dot_best,
#         'apogee_m': h_best,
#         'solution': sol_best,
#         'tb_grid': tb_refine,
#         'apogees_grid': apogees_ref,
#     }

# # --- Optimization: for a fixed total prop mass, find best burn time ---
# M_total_prop = m_prop  # current total prop mass (kg)
# # use current u_e as the constant exhaust velocity assumption
# u_e0 = u_e
# print('\nOptimizing burn time distribution for fixed total prop mass...')
# opt = optimize_burn_time_for_total_prop(M_total_prop, u_e0,
#                                         tb_min=0.5, tb_max=60.0,
#                                         coarse_N=40, refine_N=200, t_max=400.0)

# print(f"Optimal burn time t_b = {opt['t_b_opt']:.3f} s, m_dot = {opt['m_dot_opt']:.3f} kg/s, apogee = {opt['apogee_m']:.1f} m")

# plt.figure(figsize=(8, 4))
# plt.plot(opt['tb_grid'], np.array(opt['apogees_grid']) / 1000.0, '-b')
# plt.axvline(opt['t_b_opt'], color='r', linestyle='--', label=f"t_b_opt={opt['t_b_opt']:.2f}s")
# plt.xlabel('Burn time (s)')
# plt.ylabel('Apogee (km)')
# plt.title('Refined Apogee vs Burn Time (fixed total prop mass)')
# plt.grid(True)
# plt.legend()
# try:
#     np.savetxt('apogee_vs_burn_refined.csv', np.column_stack((opt['tb_grid'], opt['apogees_grid'])),
#                 header='t_b_s,apogee_m', delimiter=',', comments='')
#     plt.savefig('apogee_vs_burn_refined.png', dpi=200)
#     print('Saved refined apogee_vs_burn_refined.png and .csv')
# except Exception as e:
#     print('Warning: could not save refined outputs:', e)
# plt.show()
