"""
Main Flight Calculator

Flight model for a vertical rocket launch including:
- ISA atmosphere
- Mach-dependent drag coefficient
- Mass variation during burn, thrust, drag, and gravity

Run as a script to simulate and plot altitude/velocity.
"""

# Notes / Assumptions:
# - Units: SI throughout (meters, seconds, kilograms, Newtons).
# - Atmosphere: layered ISA up to ~84.9 km; above that an exponential
#   isothermal approximation is used. `air_conditions(h)` returns
#   (T, P, rho, a) where `a` is the local speed of sound (m/s).
# - Drag: modeled with an empirical Mach-dependent `drag_coefficient(M)`.
# - Propulsion: constant thrust `J` during burn time `t_b`; mass flow
#   `m_dot` is constant while burning and mass decreases linearly.
# - Gravity: constant standard gravity `g_e` used (vertical 1D model).
# - This is a simple 1D vertical flight model intended for quick
#   sensitivity studies and comparisons (not a full guidance/CFD tool).

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import argparse
import sys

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
t_b = 9                             # burn time [s]
m_dot_LOX = 1.0088                  # propellant LOX flow [kg/s], originally 1.067 kg/s before new venturis
m_dot_IPA = 1.1038                  # propellant IPA flow [kg/s], similar
m_dot = m_dot_LOX + m_dot_IPA

# geometry
A_cross = np.pi * (0.2032 / 2.0) ** 2   # m^2 (0.2032 m = 8 in)

# thrust
J_lbf = 1000                    # lbf (design)
J = J_lbf * c_lbfN              # N

# masses
m_dry_lbm = 122                 # lbm, OpenRocket as of Recovery Calcs 02/14/26 (99.8 lb original in Progress Report #1, now updated)
m_dry = m_dry_lbm * c_lbmkg     # kg
m_prop = 1.1 * m_dot * t_b      # kg, 10% margin
m_wet = m_dry + m_prop          # kg

# derived engine/mass quantities
u_e = J / m_dot              # effective exhaust velocity (m/s)
R = m_wet / m_dry            # mass ratio

# ---------------------------------------------------------------------------
# Aerodynamic and atmosphere models
# ---------------------------------------------------------------------------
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
            a = np.sqrt(gamma_air * R_air * T)
            return T, P, rho, a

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
    a = np.sqrt(gamma_air * R_air * T)
    return T, P, rho, a

def drag_coefficient_mjolnir(h, M):
    # https://kth.diva-portal.org/smash/get/diva2:1881325/FULLTEXT01.pdf
    def Cd_sea(M):
        k1 = 0.657
        k2 = -0.151
        k3 = 0.00979
        k4 = 0.440
        k5 = -0.164
        k6 = 0.0740
        k7 = 72.1
        k8 = 0.985
        return ((k1 + k2 * M + k3 * M**2) + (k4 + k5 * M + k6 * M**2) * np.exp(-k7 * (M - k8))) / (1 + np.exp(-k7 * (M - k8)))

    def delta_Cd(h, M):
        c1 = 8.54e-5
        c2 = 1.96e-3
        c3 = -0.357
        M_safe = max(M, 1e-4)
        return h * (c1 * h + c2) * M_safe**c3
    
    return Cd_sea(M), delta_Cd(h, M)

def drag_coefficient_extended(h, M):
    # --- 1. Base empirical model ---
    Cd_base = drag_coefficient_mjolnir(h, M)[0]               # original Mjolnir fit
    Cd_hi   = drag_coefficient_mjolnir(min(h,10), M)[1]

    # --- 2. Hypersonic correction ---
    if M > 5:
        a, b = 0.4, 0.4
        Cd_base = Cd_base * (1 + a*(1 - np.exp(-b*(M-5))))

    # --- 3. Altitude extension ---
    rho = air_conditions(h)[2]
    rho0 = air_conditions(0)[2]
    k = 0.5
    Cd_alt = Cd_hi * (rho / rho0)**k

    return Cd_base + Cd_alt

# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------
def altitude_velocity_derivatives(t, y):
    """Return [dh/dt, dv/dt] for state y = [h, v]."""
    h, v = y
    # protect against negative altitudes in atmosphere model
    h_for_atm = max(h, 0.0)
    _, _, rho_air, a_air = air_conditions(h_for_atm)
    M = abs(v) / a_air if a_air > 0 else 0.0
    C_d = drag_coefficient_extended(h_for_atm, M)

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


def rocket_flight_simulation(t_max=1000.0):
    h0 = 0.0
    v0 = 0.0
    y0 = [h0, v0]
    t_span = (0.0, t_max)

    sol = solve_ivp(altitude_velocity_derivatives, t_span, y0,
                    dense_output=True, max_step=0.1, events=ground_event)
    return sol


def apogee_for_burn_time(burn_time, t_max=1000.0):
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
        v_vals = sol.y[1]
        if h_vals.size == 0:
            return 0.0, 0.0, 0.0

        # apogee
        h_max = float(np.max(h_vals))

        # determine burnout-sample: if t_b within solver time, sample at t_b,
        # otherwise use last sample (solver end)
        try:
            # determine solver end time (event or last time)
            if sol.t_events and len(sol.t_events) > 0 and sol.t_events[0].size > 0:
                t_end = float(sol.t_events[0][0])
            else:
                t_end = float(sol.t[-1])

            t_sample = min(float(t_b), t_end)
            y_at_tb = sol.sol(t_sample)
            h_at_tb = float(y_at_tb[0])
            v_at_tb = float(y_at_tb[1])
        except Exception:
            # fallback to last available sample
            h_at_tb = float(h_vals[-1])
            v_at_tb = float(v_vals[-1])

        # compute local speed of sound and Mach at burnout sample
        try:
            _, _, _, a_local = air_conditions(max(h_at_tb, 0.0))
            mach_at_tb = abs(v_at_tb) / a_local if a_local > 0 else 0.0
        except Exception:
            mach_at_tb = 0.0

        return h_max, v_at_tb, mach_at_tb
    finally:
        # restore globals
        t_b = t_b_old
        m_prop = m_prop_old
        m_wet = m_wet_old
        R = R_old
        u_e = u_e_old


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run flight analyses and plots.')
    parser.add_argument('--skip-basic', action='store_true', help='Skip basic trajectory simulation and comparison')
    parser.add_argument('--skip-j-sweep', action='store_true', help='Skip thrust (J) sweep analysis')
    parser.add_argument('--skip-apogee-sweep', action='store_true', help='Skip apogee vs burn-time sweep')
    parser.add_argument('--apogee-scan', action='store_true', help='Run apogee vs burn-time summary (apogee, burnout v, burnout Mach)')
    parser.add_argument('--time-scan', action='store_true', help='Run full time-series scan (height, velocity, Mach vs time) parameterized by burn time')
    parser.add_argument('--drymass-scan', action='store_true', help='Run scan vs dry mass (apogee, burnout v, burnout Mach) with burn time as parameter')
    parser.add_argument('--no-interactive', action='store_true', help='Do not prompt interactively; run non-interactive using flags')
    parser.add_argument('--include-no-drag', action='store_true', help='Include the no-drag comparison in the basic simulation')
    parser.add_argument('--optimize-fixed-prop', action='store_true', help='Run optimization of burn time for fixed total propellant mass')
    args = parser.parse_args()

    # Interactive selection
    # By default run interactively unless user passes --no-interactive
    if not args.no_interactive:
        # Ensure we are attached to a TTY for interactive input
        if not sys.stdin.isatty():
            print('Interactive mode requested but no TTY available. Exiting.')
            sys.exit(1)

        def yn(prompt, default=True):
            prompt_str = prompt + (' [Y/n]: ' if default else ' [y/N]: ')
            while True:
                resp = input(prompt_str).strip().lower()
                if resp == '':
                    return default
                if resp in ('y', 'yes'):
                    return True
                if resp in ('n', 'no'):
                    return False
                print('Please answer y or n.')

        print('\nInteractive mode: select which analyses to run. Press Enter to accept default.')
        run_basic = yn('Run basic trajectory simulation?', True)
        run_no_drag = yn('Include no-drag comparison in the basic simulation?', False)
        run_j_sweep = yn('Run thrust (J) sweep analysis?', True)
        run_apogee_scan = yn('Run apogee vs burn-time summary (apogee, burnout v, burnout Mach)?', True)
        run_time_scan = yn('Run full time-series scan (height, velocity, Mach vs time) parameterized by burn time?', False)
        run_drymass_scan = yn('Run dry-mass scan (apogee, burnout v, burnout Mach vs dry mass)?', False)
        run_opt_fixed_prop = yn('Run burn-time optimization for fixed total prop mass?', False)

        # map to args flags (store inverted values where appropriate)
        args.skip_basic = not run_basic
        args.include_no_drag = run_no_drag
        args.skip_j_sweep = not run_j_sweep
        args.apogee_scan = run_apogee_scan
        args.time_scan = run_time_scan
        args.drymass_scan = run_drymass_scan
        args.skip_apogee_sweep = not run_apogee_scan
        args.optimize_fixed_prop = run_opt_fixed_prop

        print('\nSelected analyses:')
        print(f"  Basic simulation: {'Yes' if run_basic else 'No'}")
        print(f"  Include no-drag in basic sim: {'Yes' if run_no_drag else 'No'}")
        print(f"  J sweep: {'Yes' if run_j_sweep else 'No'}")
        print(f"  Apogee summary scan: {'Yes' if run_apogee_scan else 'No'}")
        print(f"  Time-series scan: {'Yes' if run_time_scan else 'No'}")
        print(f"  Dry-mass scan: {'Yes' if run_drymass_scan else 'No'}")
        print(f"  Burn-time optimization (fixed prop mass): {'Yes' if run_opt_fixed_prop else 'No'}")
        input('\nPress Enter to begin the selected analyses...')

    # Run simulation
    # numerical with drag
    if not args.skip_basic:
        sol = rocket_flight_simulation()
        t_vals = sol.t
        h_vals = sol.y[0]
        v_vals = sol.y[1]

        # compute apogee for with-drag
        idx_apogee = np.argmax(h_vals)
        t_apogee = t_vals[idx_apogee]
        h_apogee = h_vals[idx_apogee]

        # Optionally compute no-drag comparison
        include_no_drag = getattr(args, 'include_no_drag', False)
        if include_no_drag:
            sol_no_drag = solve_ivp(altitude_velocity_derivatives_no_drag, (0.0, 200.0), [0.0, 0.0],
                                     dense_output=True, max_step=0.1, events=ground_event)
            t_nd = sol_no_drag.t
            h_nd = sol_no_drag.y[0]
            v_nd = sol_no_drag.y[1]
            idx_apogee_nd = np.argmax(h_nd)
            t_apogee_nd = t_nd[idx_apogee_nd]
            h_apogee_nd = h_nd[idx_apogee_nd]
            h_analytical = analytical_apogee_no_drag()

        print(f"Numerical (with drag)   apogee: {h_apogee:.1f} m at t = {t_apogee:.2f} s")
        if include_no_drag:
            print(f"Numerical (no drag)     apogee: {h_apogee_nd:.1f} m at t = {t_apogee_nd:.2f} s")
            print(f"Analytical (no drag)    apogee: {h_analytical:.1f} m (formula)")
        if sol.t_events[0].size > 0:
            print(f"Landed (or returned to ground) at t = {sol.t_events[0][0]:.2f} s")

        # Plot: default only with-drag; add no-drag if requested
        plt.figure(figsize=(10, 6))
        plt.subplot(3, 1, 1)
        plt.plot(t_vals, h_vals / 1000.0, label='With drag')
        if include_no_drag:
            plt.plot(t_nd, h_nd / 1000.0, '--', label='No drag (numerical)')
        plt.ylabel('Altitude (km)')
        plt.grid(True)
        plt.title('Rocket Flight Simulation')
        plt.legend()

        plt.subplot(3, 1, 2)
        plt.plot(t_vals, v_vals, label='With drag')
        if include_no_drag:
            plt.plot(t_nd, v_nd, '--', label='No drag (numerical)')
        plt.ylabel('Velocity (m/s)')
        plt.xlabel('Time (s)')
        plt.grid(True)
        plt.legend()

        # Mach vs time plot (basic simulation)
        # compute local speed of sound at each altitude sample and form Mach
        a_vals = []
        for h in h_vals:
            _, _, _, a_local = air_conditions(max(h, 0.0))
            a_vals.append(a_local)
        a_vals = np.array(a_vals)
        # avoid divide by zero
        mach_vals = np.abs(v_vals) / np.where(a_vals > 0, a_vals, np.inf)

        plt.subplot(3, 1, 3)
        plt.plot(t_vals, mach_vals, label='Mach (with drag)')
        if include_no_drag:
            a_vals_nd = []
            for h in h_nd:
                _, _, _, a_local = air_conditions(max(h, 0.0))
                a_vals_nd.append(a_local)
            a_vals_nd = np.array(a_vals_nd)
            mach_vals_nd = np.abs(v_nd) / np.where(a_vals_nd > 0, a_vals_nd, np.inf)
            plt.plot(t_nd, mach_vals_nd, '--', label='Mach (no drag)')

        plt.ylabel('Mach')
        plt.xlabel('Time (s)')
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.show()

    if not args.skip_j_sweep:
        # --- Sweep J_lbf (thrust) and reproduce apogee vs burn time (with drag) ---
        # range from 650 to 1100 lbf
        J_lbf_values = np.linspace(650.0, 1100.0, 10)
        tb_values = np.linspace(5, 15, 21)
        apogee_matrix = []
        analytical_matrix = []

        J_original = J
        try:
            for J_lbf_val in J_lbf_values:
                J = float(J_lbf_val) * c_lbfN
                # compute apogees for each burn time using current global J
                apogees_j = []
                analytical_j = []
                for tb in tb_values:
                    hmax, v_burn, mach_burn = apogee_for_burn_time(tb, t_max=300.0)
                    apogees_j.append(hmax)

                    # analytical no-drag using u_e = J / m_dot and m_prop = m_dot * tb
                    m_prop_tmp = m_dot * tb
                    m_wet_tmp = m_dry + m_prop_tmp
                    R_tmp = m_wet_tmp / m_dry if m_dry > 0 else 1.0
                    u_e_tmp = J / m_dot if m_dot > 0 else 0.0
                    try:
                        term1 = (u_e_tmp * np.log(R_tmp))**2 / (2.0 * g_e)
                        term2 = u_e_tmp * tb * (R_tmp * np.log(R_tmp) / (R_tmp - 1.0) - 1.0)
                        analytical_j.append(float(term1 - term2))
                    except Exception:
                        analytical_j.append(np.nan)

                apogee_matrix.append(apogees_j)
                analytical_matrix.append(analytical_j)
        finally:
            J = J_original
    
        # Plot sweep results
        plt.figure(figsize=(10, 6))
        for i, J_lbf_val in enumerate(J_lbf_values):
            plt.plot(tb_values, np.array(apogee_matrix[i]) / 1000.0, label=f'{int(J_lbf_val)} lbf')
        plt.xlabel('Burn time (s)')
        plt.ylabel('Apogee (km)')
        plt.title('Apogee vs Burn Time for different thrust levels (with drag)')
        plt.grid(True)
        plt.legend(title='Thrust')
        try:
            np.savetxt('apogee_vs_burn_J_sweep.csv', np.column_stack([tb_values] + apogee_matrix),
                       header=','.join(['t_b_s'] + [f'apogee_J_{int(j)}_m' for j in J_lbf_values]), delimiter=',', comments='')
            plt.savefig('apogee_vs_burn_J_sweep.png', dpi=200)
            print('Saved apogee_vs_burn_J_sweep.png and .csv')
        except Exception as e:
            print('Warning: could not save J-sweep outputs:', e)
        plt.show()

    # Default behavior for non-interactive: if neither scan flag specified,
    # run the apogee summary scan for backward compatibility.
    if args.no_interactive and (not getattr(args, 'apogee_scan', False)) and (not getattr(args, 'time_scan', False)):
        args.apogee_scan = True

    # Apogee summary scan: apogee, burnout velocity, burnout Mach vs burn time
    if getattr(args, 'apogee_scan', False):
        tb_values = np.linspace(0.0, 1.5 * t_b, 21)
        apogees = []
        burn_velocities = []
        burn_machs = []
        print('\nComputing apogee, burnout velocity, and burnout Mach vs burn time (this may take a moment)...')
        for tb in tb_values:
            h_max, v_burn, mach_burn = apogee_for_burn_time(tb, t_max=300.0)
            apogees.append(h_max)
            burn_velocities.append(v_burn)
            burn_machs.append(mach_burn)

        plt.figure(figsize=(8, 9))
        plt.subplot(3, 1, 1)
        plt.plot(tb_values, np.array(apogees) / 1000.0, '-o')
        plt.xlabel('Burn time (s)')
        plt.ylabel('Apogee (km)')
        plt.title('Apogee, Burnout Velocity, and Burnout Mach vs Burn Time (with drag)')
        plt.grid(True)

        plt.subplot(3, 1, 2)
        plt.plot(tb_values, np.array(burn_velocities), '-o', color='tab:orange')
        plt.xlabel('Burn time (s)')
        plt.ylabel('Burnout velocity (m/s)')
        plt.grid(True)

        plt.subplot(3, 1, 3)
        plt.plot(tb_values, np.array(burn_machs), '-o', color='tab:green')
        plt.xlabel('Burn time (s)')
        plt.ylabel('Burnout Mach')
        plt.grid(True)

        try:
            data_out = np.column_stack((tb_values, np.array(apogees), np.array(burn_velocities), np.array(burn_machs)))
            np.savetxt('apogee_vs_burn.csv', data_out,
                       header='t_b_s,apogee_m,burnout_v_m_s,burnout_mach', delimiter=',', comments='')
            plt.savefig('apogee_vs_burn.png', dpi=200)
            print("Saved apogee_vs_burn.png and apogee_vs_burn.csv in current directory.")
        except Exception as e:
            print('Warning: could not save apogee vs burn outputs:', e)
        plt.tight_layout()
        plt.show()

    # Full time-series scan: for each burn time, plot h(t), v(t), Mach(t) parameterized by burn time
    if getattr(args, 'time_scan', False):
        tb_values = np.linspace(1, 1.5 * t_b if t_b > 0 else 5.0, 10)
        apogees = []
        ts_list = []
        v_ts_list = []
        mach_ts_list = []
        print('\nComputing time-series (h(t), v(t), Mach(t)) for each burn time (this may take a moment)...')

        # save original globals to restore later
        J_original = J
        t_b_old = t_b
        m_prop_old = m_prop
        m_wet_old = m_wet
        R_old = R
        u_e_old = u_e

        try:
            for tb in tb_values:
                # update globals for this burn time
                t_b = float(tb)
                m_prop = m_dot * t_b
                m_wet = m_dry + m_prop
                R = m_wet / m_dry if m_dry > 0 else 1.0
                u_e = J / m_dot if m_dot > 0 else 0.0

                # run simulation
                sol = rocket_flight_simulation(t_max=400.0)

                # compute apogee
                h_vals_sim = sol.y[0]
                if h_vals_sim.size == 0:
                    apogees.append(0.0)
                    ts_list.append(np.array([0.0]))
                    v_ts_list.append(np.array([0.0]))
                    mach_ts_list.append(np.array([0.0]))
                    continue
                apogees.append(float(np.max(h_vals_sim)))

                # determine end time (event or solver end)
                if sol.t_events and len(sol.t_events) > 0 and sol.t_events[0].size > 0:
                    t_end = float(sol.t_events[0][0])
                else:
                    t_end = float(sol.t[-1])

                # sample dense solution on a fine uniform grid up to t_end
                n_sample = max(500, int(np.ceil(t_end / 0.02)))
                t_sample = np.linspace(0.0, t_end, n_sample)
                y_sample = sol.sol(t_sample)
                h_sample = y_sample[0]
                v_sample = y_sample[1]

                # compute local speed of sound and Mach at each sample
                a_sample = np.array([air_conditions(max(h, 0.0))[3] for h in h_sample])
                mach_sample = np.abs(v_sample) / np.where(a_sample > 0, a_sample, np.inf)

                ts_list.append(t_sample)
                v_ts_list.append(v_sample)
                mach_ts_list.append(mach_sample)
        finally:
            # restore globals
            J = J_original
            t_b = t_b_old
            m_prop = m_prop_old
            m_wet = m_wet_old
            R = R_old
            u_e = u_e_old

        # Plot: apogee vs burn time, then h(t), v(t) and Mach(t) parameterized by burn time
        plt.figure(figsize=(10, 12))
        plt.subplot(3, 1, 1)
        plt.plot(tb_values, np.array(apogees) / 1000.0, '-o')
        plt.xlabel('Burn time (s)')
        plt.ylabel('Apogee (km)')
        plt.title('Apogee and Time-series for different burn times (with drag)')
        plt.grid(True)

        plt.subplot(3, 1, 2)
        for i, tb in enumerate(tb_values):
            plt.plot(ts_list[i], v_ts_list[i], label=f't_b={tb:.2f}s')
        plt.xlabel('Time (s)')
        plt.ylabel('Velocity (m/s)')
        plt.grid(True)
        plt.legend(fontsize='small', ncol=2)

        plt.subplot(3, 1, 3)
        for i, tb in enumerate(tb_values):
            plt.plot(ts_list[i], mach_ts_list[i], label=f't_b={tb:.2f}s')
        plt.xlabel('Time (s)')
        plt.ylabel('Mach')
        plt.grid(True)
        plt.legend(fontsize='small', ncol=2)

        # save apogee vs burn summary and the time-series plot
        try:
            np.savetxt('apogee_vs_burn.csv', np.column_stack((tb_values, np.array(apogees))),
                       header='t_b_s,apogee_m', delimiter=',', comments='')
            plt.savefig('apogee_vs_burn.png', dpi=200)
            print("Saved apogee_vs_burn.png and apogee_vs_burn.csv in current directory.")
        except Exception as e:
            print('Warning: could not save apogee vs burn outputs:', e)
        plt.tight_layout()
        plt.show()

    # Dry-mass scan: for a set of burn times (same tb grid used in time-scan),
    # vary dry mass and compute apogee, burnout velocity, and burnout Mach.
    if getattr(args, 'drymass_scan', False):
        # use same burn-time grid as time-scan for parameterization
        # sample burn times from 1 s to 1.5 * t_b with 5 parameters
        tb_values_param = np.linspace(1.0, 1.5 * t_b if t_b > 0 else 5.0, 5)

        # dry mass sweep around current dry mass (±50%) with 9 points
        md_min = max(1e-3, 0.5 * m_dry)
        md_max = 1.5 * m_dry
        md_values = np.linspace(md_min, md_max, 9)

        # storage: for each burn time we will have arrays over md
        apogee_vs_md = []
        vburn_vs_md = []
        machburn_vs_md = []

        print('\nComputing apogee and burnout metrics vs dry mass (this may take a while)...')
        m_dry_orig = m_dry
        try:
            for tb in tb_values_param:
                apogees_for_tb = []
                v_for_tb = []
                mach_for_tb = []
                for md in md_values:
                    # temporarily set dry mass and call apogee_for_burn_time
                    m_dry = float(md)
                    hmax, v_burn, mach_burn = apogee_for_burn_time(tb, t_max=400.0)
                    apogees_for_tb.append(hmax)
                    v_for_tb.append(v_burn)
                    mach_for_tb.append(mach_burn)

                apogee_vs_md.append(apogees_for_tb)
                vburn_vs_md.append(v_for_tb)
                machburn_vs_md.append(mach_for_tb)
        finally:
            # restore original dry mass
            m_dry = m_dry_orig

        # Convert to arrays: shape (n_tb, n_md)
        apogee_vs_md = np.array(apogee_vs_md)
        vburn_vs_md = np.array(vburn_vs_md)
        machburn_vs_md = np.array(machburn_vs_md)

        # Plot apogee, burnout v, burnout Mach vs dry mass with tb as parameter
        # Vertical layout, larger for readability. Legends placed outside to the right.
        fig, axes = plt.subplots(3, 1, figsize=(7, 12), sharex=True)
        for i, tb in enumerate(tb_values_param):
            axes[0].plot(md_values, apogee_vs_md[i] / 1000.0, '-o', label=f't_b={tb:.2f}s', linewidth=2, markersize=5)
        axes[0].set_ylabel('Apogee (km)')
        axes[0].set_title('Apogee vs Dry Mass (curves for different burn times)')
        axes[0].grid(True)

        for i, tb in enumerate(tb_values_param):
            axes[1].plot(md_values, vburn_vs_md[i], '-o', label=f't_b={tb:.2f}s', linewidth=2, markersize=5)
        axes[1].set_ylabel('Burnout velocity (m/s)')
        axes[1].grid(True)

        for i, tb in enumerate(tb_values_param):
            axes[2].plot(md_values, machburn_vs_md[i], '-o', label=f't_b={tb:.2f}s', linewidth=2, markersize=5)
        axes[2].set_ylabel('Burnout Mach')
        axes[2].set_xlabel('Dry mass (kg)')
        axes[2].grid(True)

        # place a single legend outside on the right for all subplots
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='center right', bbox_to_anchor=(0.98, 0.5), fontsize='small')
        fig.tight_layout(rect=[0, 0, 0.92, 1.0])

        # Save three CSVs for later inspection
        try:
            # apogee CSV: columns = dry_mass, apogee_tb_1, apogee_tb_2, ...
            header_ap = 'dry_mass_kg,' + ','.join([f'apogee_tb_{tb:.2f}_m' for tb in tb_values_param])
            np.savetxt('apogee_vs_drymass.csv', np.column_stack((md_values, apogee_vs_md.T)), header=header_ap, delimiter=',', comments='')

            header_v = 'dry_mass_kg,' + ','.join([f'vburn_tb_{tb:.2f}_m_s' for tb in tb_values_param])
            np.savetxt('vburn_vs_drymass.csv', np.column_stack((md_values, vburn_vs_md.T)), header=header_v, delimiter=',', comments='')

            header_m = 'dry_mass_kg,' + ','.join([f'machburn_tb_{tb:.2f}' for tb in tb_values_param])
            np.savetxt('machburn_vs_drymass.csv', np.column_stack((md_values, machburn_vs_md.T)), header=header_m, delimiter=',', comments='')

            plt.savefig('drymass_scan.png', dpi=200)
            print('Saved drymass_scan.png and CSV outputs.')
        except Exception as e:
            print('Warning: could not save drymass scan outputs:', e)
        plt.tight_layout()
        plt.show()

    # Burn-time optimization for fixed total propellant mass
    if getattr(args, 'optimize_fixed_prop', False):
        print('\nOptimizing burn time distribution for fixed total propellant mass...')

        def simulate_apogee_for_total_prop(M_prop_total, t_b_current, u_e0, t_max=300.0):
            """Simulate trajectory (with drag) for a given total prop mass and burn time.

            Assumes constant exhaust velocity `u_e0` and computes thrust = m_dot * u_e0
            with m_dot = M_prop_total / t_b_current. Returns (apogee_m, solution).
            """
            m_dot_curr = M_prop_total / float(t_b_current)
            m_wet_curr = m_dry + M_prop_total

            def deriv(t, y):
                h, v = y
                h_for_atm = max(h, 0.0)
                T_air, _, rho_air, _ = air_conditions(h_for_atm)
                a_air = np.sqrt(gamma_air * R_air * T_air)
                M = abs(v) / a_air if a_air > 0 else 0.0
                C_d = drag_coefficient_extended(h, M)
                drag_force = -0.5 * rho_air * C_d * A_cross * v * abs(v)

                m = m_wet_curr - m_dot_curr * min(t, t_b_current)
                thrust = m_dot_curr * u_e0 if t <= t_b_current else 0.0

                dvdt = (thrust + drag_force) / m - g_e
                dhdt = v
                return [dhdt, dvdt]

            # use tighter tolerances and smaller max step to reduce numerical noise
            sol = solve_ivp(deriv, (0.0, t_max), [0.0, 0.0], dense_output=True,
                            rtol=1e-8, atol=1e-8, max_step=0.05, events=ground_event)

            # determine end time (event or solver end)
            if sol.t_events and len(sol.t_events) > 0 and sol.t_events[0].size > 0:
                t_end = float(sol.t_events[0][0])
            else:
                t_end = float(sol.t[-1])

            # sample dense solution on a fine uniform grid to compute a smooth apogee
            t_sample = np.linspace(0.0, t_end, max(2000, int(np.ceil( (t_end/0.02) ))))
            y_sample = sol.sol(t_sample)
            h_sample = y_sample[0]
            return float(np.max(h_sample)), sol

        def optimize_burn_time_for_total_prop(M_prop_total, u_e0, tb_min=0.5, tb_max=60.0,
                                            coarse_N=40, refine_N=200, t_max=300.0):
            """Find burn time that maximizes apogee for fixed total propellant mass.

            Uses a two-stage search: coarse grid then local refinement.
            Returns a dict with optimal burn time, corresponding m_dot, apogee, and solution.
            """
            tb_coarse = np.linspace(tb_min, tb_max, coarse_N)
            apogees = []
            for tb in tb_coarse:
                hmax, _ = simulate_apogee_for_total_prop(M_prop_total, tb, u_e0, t_max=t_max)
                apogees.append(hmax)
            apogees = np.array(apogees)
            i_best = int(np.nanargmax(apogees))
            tb_best_coarse = tb_coarse[i_best]

            # refine around best coarse value
            half_width = max((tb_max - tb_min) / coarse_N * 1.5, 0.1)
            tb_lo = max(tb_min, tb_best_coarse - half_width)
            tb_hi = min(tb_max, tb_best_coarse + half_width)
            tb_refine = np.linspace(tb_lo, tb_hi, refine_N)
            apogees_ref = []
            sols = []
            for tb in tb_refine:
                hmax, sol = simulate_apogee_for_total_prop(M_prop_total, tb, u_e0, t_max=t_max)
                apogees_ref.append(hmax)
                sols.append(sol)
            apogees_ref = np.array(apogees_ref)
            i_best_ref = int(np.nanargmax(apogees_ref))
            tb_best = float(tb_refine[i_best_ref])
            h_best = float(apogees_ref[i_best_ref])
            m_dot_best = M_prop_total / tb_best
            sol_best = sols[i_best_ref]

            return {
                't_b_opt': tb_best,
                'm_dot_opt': m_dot_best,
                'apogee_m': h_best,
                'solution': sol_best,
                'tb_grid': tb_refine,
                'apogees_grid': apogees_ref,
            }

        M_total_prop = m_prop   # current total prop mass (kg)
        u_e0 = u_e              # constant exhaust velocity assumption

        opt = optimize_burn_time_for_total_prop(
            M_total_prop, u_e0,
            tb_min=0.5, tb_max=60.0,
            coarse_N=40, refine_N=200, t_max=400.0
        )

        print(f"Optimal burn time t_b = {opt['t_b_opt']:.3f} s, "
            f"m_dot = {opt['m_dot_opt']:.3f} kg/s, "
            f"apogee = {opt['apogee_m']:.1f} m")

        plt.figure(figsize=(8, 4))
        plt.plot(opt['tb_grid'], np.array(opt['apogees_grid']) / 1000.0, '-b')
        plt.axvline(opt['t_b_opt'], color='r', linestyle='--',
                    label=f"t_b_opt={opt['t_b_opt']:.2f}s")
        plt.xlabel('Burn time (s)')
        plt.ylabel('Apogee (km)')
        plt.title('Refined Apogee vs Burn Time (fixed total prop mass)')
        plt.grid(True)
        plt.legend()

        try:
            np.savetxt(
                'apogee_vs_burn_refined.csv',
                np.column_stack((opt['tb_grid'], opt['apogees_grid'])),
                header='t_b_s,apogee_m', delimiter=',', comments=''
            )
            plt.savefig('apogee_vs_burn_refined.png', dpi=200)
            print('Saved apogee_vs_burn_refined.png and .csv')
        except Exception as e:
            print('Warning: could not save refined outputs:', e)

        plt.show()

    # Final concise summary for quick inspection
    print('\nSelected analyses complete.')
    if not args.skip_basic:
        try:
            print(f"Summary: Numerical (with drag) apogee = {h_apogee:.1f} m at t = {t_apogee:.2f} s")
            if include_no_drag:
                print(f"  Numerical (no drag) apogee = {h_apogee_nd:.1f} m at t = {t_apogee_nd:.2f} s")
                print(f"  Analytical (no drag) apogee = {h_analytical:.1f} m")
        except Exception:
            # in case some values are not available
            pass

# # Diagnostic: Cd vs Mach
# M_range = np.linspace(0.0, 6.0, 301)
# h_range = [0, 10, 25, 50, 100]
# Cd_vals_mjolnir = [[drag_coefficient_mjolnir(h, M) for M in M_range] for h in h_range]
# Cd_vals_extended_mjolnir = [[drag_coefficient_extended(h, M) for M in M_range] for h in h_range]

# plt.figure(figsize=(8, 4))
# # plt.plot(M_range, Cd_vals, '-k')
# for C_h in Cd_vals_mjolnir:
#     idx = Cd_vals_mjolnir.index(C_h)
#     plt.plot(M_range, C_h, color = 'black', label = f'h = {h_range[idx]} km')
# for C_h in Cd_vals_extended_mjolnir:
#     idx = Cd_vals_extended_mjolnir.index(C_h)
#     plt.plot(M_range, C_h, color = 'red', label = f'h = {h_range[idx]} km')
# plt.xlabel('Mach number')
# plt.ylabel('Drag coefficient Cd')
# plt.title('Drag coefficient vs Mach (model)')
# plt.grid(True)
# plt.ylim(0, max(1.5, max(Cd_vals_extended_mjolnir[-1]) * 1.1))
# plt.show()
