import casadi as ca
from pythonfmu import Fmi2Causality, Fmi2Variability, Fmi2Slave, Real
import logging

class EVMPCCasADi:
    """EV MPC Controller using CasADi with SOC management"""

    def __init__(self, N_horizon=10):
        # MPC Parameters
        self.N = N_horizon
        self.dt = 0.1

        # Vehicle parameters
        self.m, self.r, self.g = 1500.0, 0.35, 9.81
        self.eta, self.rho = 0.9, 1.225
        self.Cd, self.A, self.Cr = 0.3, 2.3, 0.015

        # Battery
        self.V_batt = 400.0
        self.Q_batt = 75.0 * 3600
        self.soc_min, self.soc_max = 0.1, 0.95

        # Constraints
        self.T_min, self.T_max = -200.0, 250.0
        self.v_max = 30.0
        self.T_rough_min = 20.0

        # Weights
        self.alpha, self.beta = 1.0, 2.0
        self.gamma, self.delta = 10.0, 8.0
        self.epsilon, self.zeta = 12.0, 10.0
        self.soc_weight, self.theta = 5.0, 20.0

        # SOC targets
        self.soc_target, self.soc_critical = 0.5, 0.15

        self._setup_optimization()

    def road_slope(self, x):
        return 0.05 * ca.sin(0.02 * x)

    def road_roughness(self, x):
        return ca.if_else(ca.logic_and(x >= 50, x <= 80), 3.0,
                          ca.if_else(ca.logic_and(x >= 150, x <= 180), 2.0, 0.5))

    def road_curvature(self, x):
        return ca.if_else(ca.logic_and(x >= 100, x <= 120), 0.1,
                          ca.if_else(ca.logic_and(x >= 200, x <= 220), 0.08, 0.01))

    def road_friction(self, x):
        return ca.if_else(ca.logic_and(x >= 100, x <= 120), 0.7,
                          ca.if_else(ca.logic_and(x >= 200, x <= 220), 0.6, 0.9))

    def dynamics_fn(self, state, torque):
        v, x, soc = state
        theta = self.road_slope(x)
        mu = self.road_friction(x)
        F_drive = torque / self.r
        F_gravity = self.m * self.g * ca.sin(theta)
        F_drag = 0.5 * self.rho * self.Cd * self.A * v ** 2
        F_roll = self.Cr * self.m * self.g * ca.cos(theta)
        a = (F_drive - F_gravity - F_drag - F_roll) / self.m
        v_next = ca.fmax(0, v + a * self.dt)
        x_next = x + v * self.dt + 0.5 * a * self.dt ** 2
        omega = v / self.r
        P_mech = ca.fabs(torque * omega)
        P_elec = ca.if_else(torque >= 0, P_mech / self.eta, -P_mech * self.eta)
        E = P_elec * self.dt
        soc_next = soc - E / (self.V_batt * self.Q_batt)
        soc_next = ca.fmax(ca.fmin(soc_next, self.soc_max), self.soc_min)
        return ca.vertcat(v_next, x_next, soc_next)

    def _setup_optimization(self):
        opt_vars, constraints = [], []
        lbx, ubx, lbg, ubg = [], [], [], []
        self.X0 = ca.MX.sym('X0', 3)
        Xk = ca.MX.sym('X_0', 3)
        opt_vars.append(Xk)
        lbx += [0, -ca.inf, self.soc_min]
        ubx += [self.v_max, ca.inf, self.soc_max]
        constraints.append(Xk - self.X0)
        lbg += [0, 0, 0];
        ubg += [0, 0, 0]
        cost = 0
        for k in range(self.N):
            Uk = ca.MX.sym(f'U_{k}')
            Xk_next = ca.MX.sym(f'X_{k + 1}', 3)
            opt_vars += [Uk, Xk_next]
            lbx += [self.T_min] + [0, -ca.inf, self.soc_min]
            ubx += [self.T_max] + [self.v_max, ca.inf, self.soc_max]
            constraints.append(Xk_next - self.dynamics_fn(Xk, Uk))
            lbg += [0, 0, 0];
            ubg += [0, 0, 0]
            v, x, soc = Xk[0], Xk[1], Xk[2]
            R = self.road_roughness(x)
            mu = self.road_friction(x)
            kappa = self.road_curvature(x)
            energy = self.alpha * ca.fabs(Uk * (v / self.r)) / self.eta * self.dt
            progress = -self.beta * v * self.dt
            slip = self.gamma * (1 - mu) * Uk ** 2 / 1000
            curve = self.delta * kappa * v ** 2
            torque_def = ca.fmax(0, self.T_rough_min - ca.fmin(ca.fabs(Uk), self.T_rough_min))
            rough_torque = self.epsilon * R * torque_def
            rough_speed = self.zeta * R * v ** 2
            soc_dev = self.soc_weight * (soc - self.soc_target) ** 2
            low_soc = ca.if_else(soc < self.soc_critical, self.theta * (self.soc_critical - soc) ** 2, 0)
            cost += energy + progress + slip + curve + rough_torque + rough_speed + soc_dev + low_soc
            Xk = Xk_next
        self.nlp = {'x': ca.vertcat(*opt_vars), 'f': cost, 'g': ca.vertcat(*constraints), 'p': self.X0}
        opts = {'ipopt.print_level': 0, 'ipopt.max_iter': 100, 'ipopt.tol': 1e-4, 'print_time': 0}
        self.solver = ca.nlpsol('solver', 'ipopt', self.nlp, opts)
        self.lbx, self.ubx, self.lbg, self.ubg = lbx, ubx, lbg, ubg

    def solve(self, initial_state, x0_guess=None):
        if x0_guess is None:
            x0_guess = list(initial_state)
            for k in range(self.N):
                torque_guess = 30 if initial_state[2] < 0.2 else (80 if initial_state[0] < 10 else 40)
                x0_guess += [torque_guess, initial_state[0], initial_state[1] + k * 2, initial_state[2]]
        try:
            sol = self.solver(x0=x0_guess, lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg, p=initial_state)
            if self.solver.stats()['success']:
                opt = sol['x'].full().flatten()
                return opt[3], opt
        except Exception as e:
            logging.error(f"Solver error: {e}")
        return self._fallback_control(initial_state), None

    def _fallback_control(self, state):
        v, x, soc = state
        if soc < 0.15: return 20
        if soc < 0.3: return 40
        if v < 10: return 100
        if v > 20: return 20
        return 60


class EVMPCFmu(Fmi2Slave):
    """FMU wrapper for IPG CarMaker integration"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mpc = EVMPCCasADi(N_horizon=15)
        self.velocity, self.position, self.soc = 0.0, 0.0, 0.8
        self.optimal_torque, self.battery_power, self.battery_current = 0.0, 0.0, 0.0
        self.prev_solution = None
        # Register inputs
        self.register_variable(
            Real('velocity', causality=Fmi2Causality.input, variability=Fmi2Variability.continuous),
            self.get_velocity, self.set_velocity
        )
        self.register_variable(
            Real('position', causality=Fmi2Causality.input, variability=Fmi2Variability.continuous),
            self.get_position, self.set_position
        )
        self.register_variable(
            Real('soc', causality=Fmi2Causality.input, variability=Fmi2Variability.continuous),
            self.get_soc, self.set_soc
        )
        # Register outputs
        self.register_variable(
            Real('optimal_torque', causality=Fmi2Causality.output, variability=Fmi2Variability.continuous),
            self.get_optimal_torque
        )
        self.register_variable(
            Real('battery_power', causality=Fmi2Causality.output, variability=Fmi2Variability.continuous),
            self.get_battery_power
        )
        self.register_variable(
            Real('battery_current', causality=Fmi2Causality.output, variability=Fmi2Variability.continuous),
            self.get_battery_current
        )

    def get_velocity(self):
        return self.velocity

    def set_velocity(self, v):
        self.velocity = v

    def get_position(self):
        return self.position

    def set_position(self, x):
        self.position = x

    def get_soc(self):
        return self.soc

    def set_soc(self, s):
        self.soc = max(0.05, min(0.98, s))

    def get_optimal_torque(self):
        return self.optimal_torque

    def get_battery_power(self):
        return self.battery_power

    def get_battery_current(self):
        return self.battery_current

    def do_step(self, current_time, step_size):
        try:
            state = [self.velocity, self.position, self.soc]
            torque, sol = self.mpc.solve(state, self.prev_solution)
            self.optimal_torque, self.prev_solution = torque, sol
            omega = self.velocity / self.mpc.r
            P_mech = abs(torque * omega)
            self.battery_power = (P_mech / self.mpc.eta if torque >= 0 else -P_mech * self.mpc.eta) / 1000.0
            self.battery_current = (self.battery_power * 1000.0 / self.mpc.V_batt) if self.mpc.V_batt > 0 else 0.0
            return True
        except Exception as e:
            logging.error(f"Error in do_step: {e}")
            self.optimal_torque = self.mpc._fallback_control([self.velocity, self.position, self.soc])
            self.battery_power = 0.0
            self.battery_current = 0.0
            return True
